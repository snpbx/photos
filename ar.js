/* Photobooth — the printed sheet, brought to life.
 *
 * A guest points a phone at the paper and the session's film plays inside the
 * printed photographs. There is no model to download and nothing compiled per
 * print: the sheet already carries a QR code, and a QR code is a fiducial
 * marker — three finder patterns at known places in a grid of known size.
 * Finding them gives the paper's pose, and the pose is what puts moving
 * pictures back inside the still ones.
 *
 * The page hands this file the geometry the booth already had when it made the
 * sheet: the rectangles the layout reserves for photographs and for the code,
 * as fractions of the sheet, plus how many modules across the code was drawn.
 *
 * Loaded on demand, never with the page: a guest who only wants their
 * photographs should not pay for any of this.
 */
(function () {
'use strict';
if (window.BoothAR) return;

/* Acquisition searches the whole frame and is the expensive half: the code is
 * only about a tenth of the sheet across, so the frame has to be read at
 * something near a megapixel before each module is even two pixels wide.
 * Tracking afterwards only re-reads a window around the code, which is both
 * cheaper and far more precise. */
var ACQUIRE_LONG = 1100;   // long edge of the frame during acquisition, px
var TRACK_QR     = 150;    // how many px the code is scaled to while tracking
var ACQUIRE_MS   = 180;    // one acquisition pass at most this often
var HOLD_MS      = 450;    // a lost sheet keeps its last pose this long
var SMOOTH       = 0.4;    // pose blend per frame, 1 = no smoothing
var NATIVE       = 1e9;    // a budget that never scales the camera down

/* ------------------------------------------------------------------ maths */

function mul(A, B) {
  var C = new Array(9), i, j, k, s;
  for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) {
    s = 0;
    for (k = 0; k < 3; k++) s += A[i * 3 + k] * B[k * 3 + j];
    C[i * 3 + j] = s;
  }
  return C;
}

/* Projects a point, and hands back the homogeneous divisor with it: the
 * renderer needs that w to interpolate a texture in perspective. */
function px(H, x, y) {
  var w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w, w];
}

/* Three correspondences, no perspective — what the three finder patterns give
 * on their own, and a decent stand-in whenever the fourth point is missing. */
function affine3(src, dst) {
  var x0 = src[0][0], y0 = src[0][1], x1 = src[1][0], y1 = src[1][1], x2 = src[2][0], y2 = src[2][1];
  var det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
  if (Math.abs(det) < 1e-9) return null;
  function co(d0, d1, d2) {
    var a = ((d1 - d0) * (y2 - y0) - (d2 - d0) * (y1 - y0)) / det;
    var b = ((x1 - x0) * (d2 - d0) - (x2 - x0) * (d1 - d0)) / det;
    return [a, b, d0 - a * x0 - b * y0];
  }
  var a = co(dst[0][0], dst[1][0], dst[2][0]);
  var b = co(dst[0][1], dst[1][1], dst[2][1]);
  return [a[0], a[1], a[2], b[0], b[1], b[2], 0, 0, 1];
}

/* Deliberately flat.
 *
 * A QR code is a fiducial marker, but on this sheet it is a tenth of the paper
 * across, and perspective read off a marker that small is noise: the fourth
 * point a code can offer — its alignment pattern — sits *inside* the triangle
 * of the other three, so locating it to within a pixel, which is as well as it
 * can be done, still swings the projective terms wildly once they are carried
 * out to the edges of the sheet. Measured, it made a square-on read four times
 * worse and was not found at all on the tilted ones that might have wanted it.
 *
 * So the pose is an affine fit from the three finder patterns, which is exact
 * for a print held square to the camera, forgiving of one turned in its own
 * plane, and wrong by a couple of per cent at a pronounced tilt — which is what
 * the hint on screen asks guests to avoid. */
function pose(mod, ctrl) {
  return affine3(mod, ctrl);
}

function dist(a, b) { var dx = a.x - b.x, dy = a.y - b.y; return Math.sqrt(dx * dx + dy * dy); }

/* ------------------------------------------------------- reading the paper */

/* Bradley's adaptive threshold. A print at a party is lit from one side as
 * often as not, and a single global cut-off loses the dark half of the sheet. */
function binarize(gray, w, h, out) {
  var S = new Float64Array((w + 1) * (h + 1));
  var x, y, rs, i;
  for (y = 0; y < h; y++) {
    rs = 0;
    for (x = 0; x < w; x++) {
      rs += gray[y * w + x];
      S[(y + 1) * (w + 1) + x + 1] = S[y * (w + 1) + x + 1] + rs;
    }
  }
  var s = Math.max(8, w >> 4), half = s >> 1, x0, x1, y0, y1, count, sum;
  for (y = 0; y < h; y++) {
    y0 = y - half < 0 ? 0 : y - half;
    y1 = y + half > h - 1 ? h - 1 : y + half;
    for (x = 0; x < w; x++) {
      x0 = x - half < 0 ? 0 : x - half;
      x1 = x + half > w - 1 ? w - 1 : x + half;
      count = (x1 - x0 + 1) * (y1 - y0 + 1);
      sum = S[(y1 + 1) * (w + 1) + x1 + 1] - S[y0 * (w + 1) + x1 + 1]
          - S[(y1 + 1) * (w + 1) + x0] + S[y0 * (w + 1) + x0];
      i = y * w + x;
      out[i] = gray[i] * count < sum * 0.89 ? 1 : 0;
    }
  }
}

/* The 1:1:3:1:1 run a finder pattern makes along any line through its middle. */
function ratio(c) {
  var total = c[0] + c[1] + c[2] + c[3] + c[4];
  if (total < 7) return 0;
  var m = total / 7, tol = m / 2;
  if (Math.abs(m - c[0]) >= tol) return 0;
  if (Math.abs(m - c[1]) >= tol) return 0;
  if (Math.abs(3 * m - c[2]) >= 3 * tol) return 0;
  if (Math.abs(m - c[3]) >= tol) return 0;
  if (Math.abs(m - c[4]) >= tol) return 0;
  return m;
}

function centreFromEnd(c, end) { return end - c[4] - c[3] - c[2] / 2; }

function vscan(bin, w, h, cx, cy, m) {
  var i = Math.round(cx);
  if (i < 0 || i >= w) return NaN;
  var maxC = m * 2 + 2, c = [0, 0, 0, 0, 0], y = cy, total;
  while (y >= 0 && bin[y * w + i]) { c[2]++; y--; }
  if (y < 0) return NaN;
  while (y >= 0 && !bin[y * w + i] && c[1] < maxC) { c[1]++; y--; }
  if (y < 0 || c[1] >= maxC) return NaN;
  while (y >= 0 && bin[y * w + i] && c[0] < maxC) { c[0]++; y--; }
  if (c[0] >= maxC) return NaN;
  y = cy + 1;
  while (y < h && bin[y * w + i]) { c[2]++; y++; }
  if (y >= h) return NaN;
  while (y < h && !bin[y * w + i] && c[3] < maxC) { c[3]++; y++; }
  if (y >= h || c[3] >= maxC) return NaN;
  while (y < h && bin[y * w + i] && c[4] < maxC) { c[4]++; y++; }
  if (c[4] >= maxC) return NaN;
  total = c[0] + c[1] + c[2] + c[3] + c[4];
  if (Math.abs(total - 7 * m) * 3 >= 2 * 7 * m) return NaN;
  return ratio(c) ? centreFromEnd(c, y) : NaN;
}

function hscan(bin, w, h, cx, cy, m) {
  var j = Math.round(cy);
  if (j < 0 || j >= h) return NaN;
  var row = j * w, maxC = m * 2 + 2, c = [0, 0, 0, 0, 0], x = Math.round(cx), total;
  if (x < 0 || x >= w) return NaN;
  while (x >= 0 && bin[row + x]) { c[2]++; x--; }
  if (x < 0) return NaN;
  while (x >= 0 && !bin[row + x] && c[1] < maxC) { c[1]++; x--; }
  if (x < 0 || c[1] >= maxC) return NaN;
  while (x >= 0 && bin[row + x] && c[0] < maxC) { c[0]++; x--; }
  if (c[0] >= maxC) return NaN;
  x = Math.round(cx) + 1;
  while (x < w && bin[row + x]) { c[2]++; x++; }
  if (x >= w) return NaN;
  while (x < w && !bin[row + x] && c[3] < maxC) { c[3]++; x++; }
  if (x >= w || c[3] >= maxC) return NaN;
  while (x < w && bin[row + x] && c[4] < maxC) { c[4]++; x++; }
  if (c[4] >= maxC) return NaN;
  total = c[0] + c[1] + c[2] + c[3] + c[4];
  if (Math.abs(total - 7 * m) * 3 >= 2 * 7 * m) return NaN;
  return ratio(c) ? centreFromEnd(c, x) : NaN;
}

function keep(out, x, y, m) {
  for (var i = 0; i < out.length; i++) {
    var p = out[i];
    if (Math.abs(p.x - x) <= m && Math.abs(p.y - y) <= m &&
        Math.abs(p.m - m) <= Math.max(1, m * 0.6)) {
      var n = p.n + 1;
      p.x = (p.x * p.n + x) / n; p.y = (p.y * p.n + y) / n; p.m = (p.m * p.n + m) / n; p.n = n;
      return;
    }
  }
  out.push({ x: x, y: y, m: m, n: 1 });
}

function confirm(bin, w, h, cx, cy, m, out) {
  var y2 = vscan(bin, w, h, cx, cy, m);
  if (isNaN(y2)) return false;
  var x2 = hscan(bin, w, h, cx, y2, m);
  if (isNaN(x2)) return false;
  keep(out, x2, y2, m);
  return true;
}

function findPatterns(bin, w, h) {
  var out = [], c = [0, 0, 0, 0, 0], y, x, st, row, m;
  for (y = 0; y < h; y += 2) {
    c[0] = c[1] = c[2] = c[3] = c[4] = 0;
    st = 0; row = y * w;
    for (x = 0; x < w; x++) {
      if (bin[row + x]) {
        if (st & 1) st++;
        c[st]++;
      } else if ((st & 1) === 0) {
        if (st === 4) {
          m = ratio(c);
          if (m && confirm(bin, w, h, centreFromEnd(c, x), y, m, out)) {
            c[0] = c[1] = c[2] = c[3] = c[4] = 0; st = 0;
          } else {
            c[0] = c[2]; c[1] = c[3]; c[2] = c[4]; c[3] = 1; c[4] = 0; st = 3;
          }
        } else {
          st++; c[st]++;
        }
      } else {
        c[st]++;
      }
    }
    if (st === 4) {
      m = ratio(c);
      if (m) confirm(bin, w, h, centreFromEnd(c, w), y, m, out);
    }
  }
  return out;
}

/* Three of them, in a right angle, at one scale — anything else in the frame
 * that happens to make the run is thrown out here. */
function score(a, b, c) {
  var mn = Math.min(a.m, b.m, c.m), mx = Math.max(a.m, b.m, c.m);
  if (mn <= 0 || mx / mn > 1.8) return 0;
  var ab = dist(a, b), bc = dist(b, c), ac = dist(a, c), hyp, l1, l2;
  if (ab >= bc && ab >= ac)      { hyp = ab; l1 = bc; l2 = ac; }
  else if (bc >= ab && bc >= ac) { hyp = bc; l1 = ab; l2 = ac; }
  else                           { hyp = ac; l1 = ab; l2 = bc; }
  if (hyp < 7 * mn) return 0;
  var asym = Math.abs(l1 - l2) / hyp;
  var right = Math.abs(l1 * l1 + l2 * l2 - hyp * hyp) / (hyp * hyp);
  if (asym > 0.35 || right > 0.4) return 0;
  return (a.n + b.n + c.n) / ((1 + asym * 3) * (1 + right * 3) * (mx / mn));
}

function pick3(cands) {
  var list = cands.filter(function (c) { return c.n >= 2; });
  if (list.length < 3) list = cands.slice();
  if (list.length < 3) return null;
  if (list.length > 9) {
    list.sort(function (a, b) { return b.n - a.n; });
    list = list.slice(0, 9);
  }
  var best = null, bestScore = 0, i, j, k, s;
  for (i = 0; i < list.length - 2; i++)
    for (j = i + 1; j < list.length - 1; j++)
      for (k = j + 1; k < list.length; k++) {
        s = score(list[i], list[j], list[k]);
        if (s > bestScore) { bestScore = s; best = [list[i], list[j], list[k]]; }
      }
  return best;
}

/* A QR code is never mirrored, so the sign of the cross product says which of
 * the two far patterns is the top-right one and which is the bottom-left. */
function order(t) {
  var a = t[0], b = t[1], c = t[2];
  var ab = dist(a, b), bc = dist(b, c), ac = dist(a, c), tl, p, q;
  if (bc >= ab && bc >= ac)      { tl = a; p = b; q = c; }
  else if (ac >= ab && ac >= bc) { tl = b; p = a; q = c; }
  else                           { tl = c; p = a; q = b; }
  var cr = (p.x - tl.x) * (q.y - tl.y) - (p.y - tl.y) * (q.x - tl.x);
  return cr > 0 ? { tl: tl, tr: p, bl: q } : { tl: tl, tr: q, bl: p };
}

/* Everything above, in order: returns the correspondences between the code's
 * own module grid and the picture, which is all a pose needs. */
function readCode(bin, w, h, dim) {
  var pats = findPatterns(bin, w, h);
  var tri = pick3(pats);
  if (!tri) return null;
  var o = order(tri);
  return {
    mod: [[3.5, 3.5], [dim - 3.5, 3.5], [3.5, dim - 3.5]],
    ctrl: [[o.tl.x, o.tl.y], [o.tr.x, o.tr.y], [o.bl.x, o.bl.y]],
    m: (o.tl.m + o.tr.m + o.bl.m) / 3,
    pats: pats
  };
}

/* ------------------------------------------------------------------ stage */

var geo = null, el = {}, gl = null, prog = null, buf = null, tex = null, aaOK = false;
var stream = null, raf = 0, work = null, wctx = null;
var gray = null, bin = null, bufW = 0, bufH = 0;
var held = null, heldAt = 0, lastAcquire = 0, acquirePass = 0, smooth = null;
var running = false, soundOn = false;

function geometry() {
  if (geo) return geo;
  var node = document.getElementById('argeo');
  if (!node) return null;
  try { geo = JSON.parse(node.textContent); } catch (e) { geo = null; }
  return geo;
}

/* Where the code's module grid sits on the paper. The booth reserves a
 * rectangle, draws the largest square that fits inside it, and the generator
 * puts a one-module quiet zone around the symbol — so the symbol itself is
 * inset from that square by exactly one module. */
function printToModule(g, box) {
  var W = g.sheet[0], H = g.sheet[1];
  var bw = box[2] * W, bh = box[3] * H;
  var side = Math.min(bw, bh);
  var ox = box[0] * W + bw / 2 - side / 2;
  var oy = box[1] * H + bh / 2 - side / 2;
  var q = side / (g.dim + 2);
  var sym = side - 2 * q;
  var k = g.dim / sym;
  return [k, 0, -k * (ox + q), 0, k, -k * (oy + q), 0, 0, 1];
}

/* Two codes on a sheet that gets cut in half look identical to a camera, and
 * only one of them can be the one in front of it. The right guess is the one
 * that leaves its half of the paper inside the picture. */
function coverage(H, g, region, fw, fh) {
  var W = g.sheet[0], HH = g.sheet[1], hit = 0, n = 0, i, j, p;
  for (i = 0; i <= 4; i++)
    for (j = 0; j <= 4; j++) {
      p = px(H, (region[0] + region[2] * i / 4) * W, (region[1] + region[3] * j / 4) * HH);
      n++;
      if (p[2] > 0 && p[0] >= -fw * 0.1 && p[1] >= -fh * 0.1 &&
          p[0] < fw * 1.1 && p[1] < fh * 1.1) hit++;
    }
  return hit / n;
}

/* Two codes on a sheet look identical to a camera and carry the same address,
 * so coverage alone cannot say which of them is the one being pointed at: when
 * the whole sheet is in the picture both halves are equally in view, and
 * guessing wrong paints the film half a sheet away from the photographs.
 *
 * The tell is the other code. If this guess is the right one, the sheet's
 * remaining codes land where finder patterns were actually seen; if it is the
 * wrong one, they land on nothing. */
function echoScore(H, g, exclude, pats, m) {
  var best = 0, ri, qi, box, A, k, ox, oy, i, want, got, p, q, near;
  for (ri = 0; ri < g.regions.length; ri++)
    for (qi = 0; qi < g.regions[ri].q.length; qi++) {
      box = g.regions[ri].q[qi];
      if (box === exclude) continue;
      A = printToModule(g, box);
      k = A[0];
      if (!k) continue;
      ox = -A[2] / k; oy = -A[5] / k;      // that code's own origin, in print px
      want = [[3.5, 3.5], [g.dim - 3.5, 3.5], [3.5, g.dim - 3.5]];
      got = 0;
      for (i = 0; i < 3; i++) {
        p = px(H, ox + want[i][0] / k, oy + want[i][1] / k);
        if (p[2] <= 0) continue;
        near = false;
        for (q = 0; q < pats.length; q++)
          if (Math.abs(pats[q].x - p[0]) < m * 2 && Math.abs(pats[q].y - p[1]) < m * 2) near = true;
        if (near) got++;
      }
      if (got / 3 > best) best = got / 3;
    }
  return best;
}

function ensureBuffers(w, h) {
  if (bufW === w && bufH === h) return;
  bufW = w; bufH = h;
  gray = new Uint8Array(w * h);
  bin = new Uint8Array(w * h);
}

/* Reads a rectangle of the camera frame into the work canvas and looks for the
 * code in it. Hands back the pose in camera-frame pixels. */
function analyse(rect, longEdge, dim) {
  var vw = el.cam.videoWidth, vh = el.cam.videoHeight;
  if (!vw || !vh) return null;
  var scale = Math.min(1, longEdge / Math.max(rect.w, rect.h));
  var w = Math.max(40, Math.round(rect.w * scale));
  var h = Math.max(40, Math.round(rect.h * scale));
  if (work.width !== w || work.height !== h) { work.width = w; work.height = h; }
  wctx.drawImage(el.cam, rect.x, rect.y, rect.w, rect.h, 0, 0, w, h);
  var img;
  try { img = wctx.getImageData(0, 0, w, h); } catch (e) { return null; }
  ensureBuffers(w, h);
  var d = img.data, i, j, n = w * h;
  for (i = 0, j = 0; i < n; i++, j += 4)
    gray[i] = (d[j] * 306 + d[j + 1] * 601 + d[j + 2] * 117) >> 10;
  binarize(gray, w, h, bin);
  var read = readCode(bin, w, h, dim);
  if (!read) return null;
  // back from work-canvas pixels to camera-frame pixels
  var sx = rect.w / w, sy = rect.h / h, k;
  for (k = 0; k < read.ctrl.length; k++) {
    read.ctrl[k][0] = read.ctrl[k][0] * sx + rect.x;
    read.ctrl[k][1] = read.ctrl[k][1] * sy + rect.y;
  }
  for (k = 0; k < read.pats.length; k++) {
    read.pats[k] = { x: read.pats[k].x * sx + rect.x,
                     y: read.pats[k].y * sy + rect.y,
                     m: read.pats[k].m * (sx + sy) / 2 };
  }
  read.m *= (sx + sy) / 2;
  return read;
}

function blend(prev, next) {
  if (!prev || prev.length !== next.length) return next;
  var out = [], i, dx, dy, far = 0;
  for (i = 0; i < next.length; i++) {
    dx = next[i][0] - prev[i][0];
    dy = next[i][1] - prev[i][1];
    if (Math.sqrt(dx * dx + dy * dy) > bufW * 0.5) far = 1;
  }
  if (far) return next;
  for (i = 0; i < next.length; i++)
    out.push([prev[i][0] + (next[i][0] - prev[i][0]) * SMOOTH,
              prev[i][1] + (next[i][1] - prev[i][1]) * SMOOTH]);
  return out;
}

/* ----------------------------------------------------------------- webgl */

/* A preprocessor directive has to start its own line, so these are joined
 * with newlines rather than run together. */
var VERT = [
  'attribute vec3 a_pos; attribute vec2 a_uv; attribute vec2 a_local;',
  'varying vec2 v_uv; varying vec2 v_local;',
  'void main(){',
  '  v_uv = a_uv; v_local = a_local;',
  // the homogeneous divisor rides in as w, so the card interpolates the
  // texture in perspective for free
  '  gl_Position = vec4(a_pos.xy, 0.0, a_pos.z);',
  '}'
].join('\n');

var FRAG = [
  '#ifdef GL_OES_standard_derivatives',
  '#extension GL_OES_standard_derivatives : enable',
  '#endif',
  'precision mediump float;',
  'uniform sampler2D u_tex; uniform vec2 u_half; uniform float u_radius; uniform float u_alpha;',
  'varying vec2 v_uv; varying vec2 v_local;',
  'void main(){',
  '  vec2 p = v_local * u_half;',
  '  vec2 q = abs(p) - (u_half - u_radius);',
  '  float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - u_radius;',
  '#ifdef GL_OES_standard_derivatives',
  '  float aa = fwidth(d) + 0.0001;',
  '#else',
  '  float aa = max(u_half.x, u_half.y) * 0.01 + 0.0001;',
  '#endif',
  '  float mask = 1.0 - smoothstep(-aa, aa, d);',
  '  vec4 c = texture2D(u_tex, v_uv);',
  '  gl_FragColor = vec4(c.rgb * mask * u_alpha, mask * u_alpha);',
  '}'
].join('\n');

function shader(type, src) {
  var s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) return null;
  return s;
}

function initGL(canvas) {
  gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: true })
    || canvas.getContext('experimental-webgl', { alpha: true, premultipliedAlpha: true });
  if (!gl) return false;
  aaOK = !!gl.getExtension('OES_standard_derivatives');
  var vs = shader(gl.VERTEX_SHADER, VERT), fs = shader(gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) return false;
  prog = gl.createProgram();
  gl.attachShader(prog, vs); gl.attachShader(prog, fs);
  gl.bindAttribLocation(prog, 0, 'a_pos');
  gl.bindAttribLocation(prog, 1, 'a_uv');
  gl.bindAttribLocation(prog, 2, 'a_local');
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return false;
  gl.useProgram(prog);
  buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(0);
  gl.enableVertexAttribArray(1);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
  gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 28, 12);
  gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 28, 20);
  tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  return true;
}

/* The film, cropped to the slot the way the booth cropped the photograph that
 * is printed there — scaled to cover, centred, nothing stretched. */
function uvCover(slotAspect, filmAspect) {
  var uw = 1, uh = 1;
  if (filmAspect > slotAspect) uw = slotAspect / filmAspect;
  else uh = filmAspect / slotAspect;
  return [(1 - uw) / 2, (1 - uh) / 2, uw, uh];
}

function paintSlots(H, slots, g, cw, ch, alpha) {
  var W = g.sheet[0], HH = g.sheet[1];
  var fw = el.film.videoWidth || 4, fh = el.film.videoHeight || 3;
  var filmAspect = fw / fh;
  var verts = new Float32Array(7 * 6);
  var loc = {
    half: gl.getUniformLocation(prog, 'u_half'),
    radius: gl.getUniformLocation(prog, 'u_radius'),
    alpha: gl.getUniformLocation(prog, 'u_alpha')
  };
  var i, s;
  for (i = 0; i < slots.length; i++) {
    s = slots[i];
    var sw = s[2] * W, sh = s[3] * HH;
    var cx = s[0] * W + sw / 2, cy = s[1] * HH + sh / 2;
    var hw = sw / 2, hh = sh / 2;
    var th = (s[4] || 0) * Math.PI / 180, co = Math.cos(th), si = Math.sin(th);
    var uv = uvCover(sw / sh, filmAspect);
    var corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    var proj = [], k, lx, ly, p;
    for (k = 0; k < 4; k++) {
      lx = corners[k][0] * hw; ly = corners[k][1] * hh;
      p = px(H, cx + lx * co - ly * si, cy + lx * si + ly * co);
      proj.push(p);
    }
    if (proj[0][2] <= 0 || proj[1][2] <= 0 || proj[2][2] <= 0 || proj[3][2] <= 0) continue;
    var wmax = Math.max(proj[0][2], proj[1][2], proj[2][2], proj[3][2]);
    var tri = [0, 1, 2, 0, 2, 3], v = 0, idx, wN;
    for (k = 0; k < 6; k++) {
      idx = tri[k];
      p = proj[idx];
      wN = p[2] / wmax;
      verts[v++] = (p[0] / cw * 2 - 1) * wN;
      verts[v++] = (1 - p[1] / ch * 2) * wN;
      verts[v++] = wN;
      verts[v++] = uv[0] + (corners[idx][0] * 0.5 + 0.5) * uv[2];
      verts[v++] = uv[1] + (corners[idx][1] * 0.5 + 0.5) * uv[3];
      verts[v++] = corners[idx][0];
      verts[v++] = corners[idx][1];
    }
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
    gl.uniform2f(loc.half, hw, hh);
    gl.uniform1f(loc.radius, (s[5] || 0) * Math.min(sw, sh));
    gl.uniform1f(loc.alpha, alpha);
    gl.drawArrays(gl.TRIANGLES, 0, 6);
  }
}

/* --------------------------------------------------------------- the loop */

function frame() {
  if (!running) return;
  raf = requestAnimationFrame(frame);
  var g = geometry();
  if (!g || !el.cam.videoWidth) return;

  var vw = el.cam.videoWidth, vh = el.cam.videoHeight, now = Date.now();
  var found = null;

  if (held && now - heldAt < HOLD_MS) {
    // Follow the code where it was: a small window, read closely.
    var m = held.m, pad = m * (g.dim + 2) * 1.6;
    var cx = held.ctrl[0][0], cy = held.ctrl[0][1], k;
    for (k = 1; k < held.ctrl.length; k++) { cx += held.ctrl[k][0]; cy += held.ctrl[k][1]; }
    cx /= held.ctrl.length; cy /= held.ctrl.length;
    var rect = {
      x: Math.max(0, cx - pad), y: Math.max(0, cy - pad),
      w: Math.min(vw, cx + pad) - Math.max(0, cx - pad),
      h: Math.min(vh, cy + pad) - Math.max(0, cy - pad)
    };
    if (rect.w > 30 && rect.h > 30)
      found = analyse(rect, TRACK_QR * 3, g.dim);
  }

  if (!found && now - lastAcquire > ACQUIRE_MS) {
    lastAcquire = now;
    // The whole frame first, scaled down — that finds a sheet held close, in
    // one pass. Then the frame at its own resolution, in four windows that
    // overlap by a fifth: a code a tenth of the sheet across simply does not
    // survive being shrunk, and no amount of searching a blurred copy of it
    // will bring the modules back.
    var step = acquirePass++ % 5, r, budget;
    if (step === 0) {
      r = { x: 0, y: 0, w: vw, h: vh };
      budget = ACQUIRE_LONG;
    } else {
      r = { x: vw * ((step === 1 || step === 3) ? 0 : 0.4),
            y: vh * ((step === 1 || step === 2) ? 0 : 0.4),
            w: vw * 0.6, h: vh * 0.6 };
      budget = NATIVE;
    }
    found = analyse(r, budget, g.dim);
  }

  if (found) {
    found.ctrl = blend(held && held.ctrl.length === found.ctrl.length ? held.ctrl : null, found.ctrl);
    held = found;
    heldAt = now;
  }

  var alive = held && now - heldAt < HOLD_MS;
  el.hint.textContent = alive ? '' : 'Point at your print — fill the frame, keep the code in shot';
  el.hint.style.opacity = alive ? '0' : '1';

  // canvas follows the preview, which is object-fit: cover over the frame
  var rectCSS = el.paint.getBoundingClientRect();
  var dpr = Math.min(2, window.devicePixelRatio || 1);
  var cw = Math.round(rectCSS.width * dpr), ch = Math.round(rectCSS.height * dpr);
  if (cw && ch && (el.paint.width !== cw || el.paint.height !== ch)) {
    el.paint.width = cw; el.paint.height = ch;
  }
  gl.viewport(0, 0, el.paint.width, el.paint.height);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  if (!alive) return;

  if (el.film.readyState >= 2) {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    try {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, el.film);
    } catch (e) { return; }
  }

  var H = pose(held.mod, held.ctrl);
  if (!H) return;

  // camera frame -> canvas pixels, the same cover fit the video preview uses
  var sc = Math.max(el.paint.width / vw, el.paint.height / vh);
  var ox = (el.paint.width - vw * sc) / 2, oy = (el.paint.height - vh * sc) / 2;
  var toCanvas = [sc, 0, ox, 0, sc, oy, 0, 0, 1];

  var best = null, bestScore = 0, ri, qi, cand, cov, sc;
  for (ri = 0; ri < geo.regions.length; ri++)
    for (qi = 0; qi < geo.regions[ri].q.length; qi++) {
      cand = mul(H, printToModule(geo, geo.regions[ri].q[qi]));
      cov = coverage(cand, geo, geo.regions[ri].r, vw, vh);
      if (cov <= 0.2) continue;
      sc = cov + 0.5 * echoScore(cand, geo, geo.regions[ri].q[qi], held.pats || [], held.m);
      if (sc > bestScore) { bestScore = sc; best = { H: cand, slots: geo.regions[ri].s }; }
    }
  if (!best) return;

  var fade = Math.min(1, (HOLD_MS - (now - heldAt)) / 200);
  paintSlots(mul(toCanvas, best.H), best.slots, geo, el.paint.width, el.paint.height, fade);
}

/* ------------------------------------------------------------------- open */

function build() {
  if (el.stage) return;
  var g = geometry();
  var wrap = document.createElement('div');
  wrap.className = 'arstage';
  wrap.innerHTML =
    '<video class="arcam" playsinline muted autoplay></video>' +
    '<canvas class="arpaint"></canvas>' +
    '<video class="arfilm" playsinline muted loop crossorigin="anonymous" preload="auto"></video>' +
    '<p class="arhint"></p>' +
    '<div class="arbar">' +
      '<button class="pill arsound" type="button">Sound on</button>' +
      '<button class="pill arclose" type="button">Close</button>' +
    '</div>';
  document.body.appendChild(wrap);
  el.stage = wrap;
  el.cam = wrap.querySelector('.arcam');
  el.paint = wrap.querySelector('.arpaint');
  el.film = wrap.querySelector('.arfilm');
  el.hint = wrap.querySelector('.arhint');
  el.sound = wrap.querySelector('.arsound');
  el.film.src = g.video;
  work = document.createElement('canvas');
  wctx = work.getContext('2d', { willReadFrequently: true });
  el.sound.addEventListener('click', function () {
    soundOn = !soundOn;
    el.film.muted = !soundOn;
    el.sound.textContent = soundOn ? 'Sound off' : 'Sound on';
  });
  wrap.querySelector('.arclose').addEventListener('click', close);
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && running) close();
  });
}

function fail(msg) {
  if (el.hint) el.hint.textContent = msg;
  else window.alert(msg);
}

function open() {
  var g = geometry();
  if (!g) return;
  build();
  if (!gl && !initGL(el.paint)) { fail('This phone cannot do the moving print.'); return; }
  running = true;
  el.stage.classList.add('on');
  document.documentElement.style.overflow = 'hidden';
  navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } }
  }).then(function (s) {
    stream = s;
    el.cam.srcObject = s;
    return el.cam.play();
  }).then(function () {
    el.film.muted = !soundOn;
    var p = el.film.play();
    if (p && p.catch) p.catch(function () {});
    held = null; heldAt = 0; lastAcquire = 0;
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(frame);
  }).catch(function (e) {
    var name = e && e.name;
    if (name === 'NotAllowedError') fail('The camera was not allowed. Turn it on for this page and tap again.');
    else if (name === 'NotFoundError') fail('No camera on this device.');
    else fail('The camera could not start.');
  });
}

function close() {
  running = false;
  cancelAnimationFrame(raf);
  raf = 0;
  if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
  if (el.cam) el.cam.srcObject = null;
  if (el.film) el.film.pause();
  if (el.stage) el.stage.classList.remove('on');
  document.documentElement.style.overflow = '';
  held = null;
}

window.BoothAR = { open: open, close: close };

/* Opened straight away: the only thing that loads this file is a tap on the
 * button that asks for it. */
if (window.__arWanted) open();

/* The test harness drives the same code the phone does — nothing below is
 * reachable from the page itself. */
window.BoothAR._test = {
  binarize: binarize, readCode: readCode, pose: pose, px: px, mul: mul,
  printToModule: printToModule, affine3: affine3,
  uvCover: uvCover, coverage: coverage, findPatterns: findPatterns, order: order,
  echoScore: echoScore, pick3: pick3
};
})();
