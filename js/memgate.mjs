// Zero-dependency ESM runtime for rakhsh-memgate (Node, Workers, browsers).

const CHAR_MAP = {
  "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و",
  "\u200c": " ", "\u200f": " ", "-": " ", "_": " ",
  "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4", "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
  "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
};

const RE_DIACRITICS = /[\u064B-\u065F\u0670\u0640]/g;
const RE_TOKEN = /[\p{L}\p{N}_]+/gu;
const RE_FA_ELONG = /([\u0600-\u06FF])\1{2,}/g;
const RE_LAT_ELONG = /([a-z])\1{2,}/g;
const RE_URL = /(https?:\/\/\S+|www\.\S+|\b[a-z0-9-]+\.(com|org|net|io|ir|dev|ai|sh|site|example)\b)/i;
const RE_EMAIL = /\b[\w.+-]+@[\w-]+\.[a-z]{2,}\b/i;
const RE_PATH = /(?:^|\s)(?:~?\/|\/[\w.-]+\/|[a-zA-Z]:\\|\S+\.(?:py|ts|js|rs|go|sql|json|jsonl|yaml|yml|env|sh|md|html|css|db|sqlite)\b)/;
const RE_TRACE = /\b(traceback|typeerror|valueerror|attributeerror|keyerror|modulenotfounderror|syntaxerror|fatal:|errno|exception:|error\s+\d{3,4}|status\s*\d{3}|failed to connect)\b/i;
const RE_CODE = /(`[^`]+`|\b(?:def|class|const|let|import|select|from|where|return|curl|sudo|chmod|git|docker|npm|pip)\b|=>|==|!=)/;
const RE_LONGNUM = /\b\d{4,}\b/;
const RE_NUM = /\d/;

const DEFAULT_KIND = { discard: "none", session: "task_state", long_term: "fact" };

// IEEE 802.3 CRC32 table (matches Python zlib.crc32 bit-for-bit)
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[i] = c >>> 0;
}

const UTF8 = new TextEncoder();

function crc32(str) {
  const bytes = UTF8.encode(str);
  let c = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

function mapChars(text) {
  let out = "";
  for (let i = 0; i < text.length; i++) out += CHAR_MAP[text[i]] ?? text[i];
  return out;
}

function normalize(text) {
  return mapChars(text).replace(RE_DIACRITICS, "").toLowerCase();
}

function decodeBase64(b64) {
  if (typeof Buffer !== "undefined") {
    const buf = Buffer.from(b64, "base64");
    return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  }
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

function sigmoid(x) {
  const c = x < -40 ? -40 : x > 40 ? 40 : x;
  return 1 / (1 + Math.exp(-c));
}

function headProbs(logits, off, outDim, kind, temp) {
  const t = Math.max(temp || 1, 1e-4);
  if (kind === "binary") {
    const p1 = sigmoid(logits[off] / t);
    return [1 - p1, p1];
  }
  if (kind === "ordinal") {
    const p = new Array(outDim + 1);
    let surv = 1;
    for (let i = 0; i < outDim; i++) {
      const h = sigmoid(logits[off + i] / t);
      p[i] = h * surv;
      surv *= (1 - h);
    }
    p[outDim] = surv;
    return p;
  }
  let mx = -Infinity;
  for (let i = 0; i < outDim; i++) {
    const v = logits[off + i] / t;
    if (v > mx) mx = v;
  }
  const p = new Array(outDim);
  let s = 0;
  for (let i = 0; i < outDim; i++) {
    p[i] = Math.exp(logits[off + i] / t - mx);
    s += p[i];
  }
  for (let i = 0; i < outDim; i++) p[i] /= (s + 1e-12);
  return p;
}

export class MemGate {
  constructor(bundle, { poisonThreshold = 0.55 } = {}) {
    this.poisonThreshold = poisonThreshold;
    this.featCfg = bundle.featurizer;
    this.h1 = bundle.h1;
    this.h2 = bundle.h2;
    this.heads = bundle.heads;
    this.temps = bundle.temps || {};

    const w = bundle.weights;
    this.w1Q = new Int8Array(decodeBase64(w.l1_W_q_i8));
    this.w1S = new Float32Array(decodeBase64(w.l1_W_s_f32));
    this.wwQ = w.wide_W_q_i8 ? new Int8Array(decodeBase64(w.wide_W_q_i8)) : null;
    this.wwS = w.wide_W_s_f32 ? new Float32Array(decodeBase64(w.wide_W_s_f32)) : null;
    this.b1 = new Float32Array(decodeBase64(w.l1_b_f32));
    this.lnG = new Float32Array(decodeBase64(w.ln_g_f32));
    this.lnB = new Float32Array(decodeBase64(w.ln_b_f32));
    this.w2 = new Float32Array(decodeBase64(w.l2_W_f32));
    this.b2 = new Float32Array(decodeBase64(w.l2_b_f32));
    this.wH = new Float32Array(decodeBase64(w.heads_W_f32));
    this.bH = new Float32Array(decodeBase64(w.heads_b_f32));

    this.outDim = 0;
    this.slices = {};
    for (const h of this.heads) {
      const d = h.kind === "binary" ? 1 : h.kind === "ordinal" ? h.labels.length - 1 : h.labels.length;
      this.slices[h.name] = { off: this.outDim, dim: d };
      this.outDim += d;
    }
  }

  static fromBundle(bundle, opts) {
    return new MemGate(bundle, opts);
  }

  static async load(filePath, opts) {
    const fs = await import("node:fs/promises");
    const raw = await fs.readFile(filePath, "utf8");
    return new MemGate(JSON.parse(raw), opts);
  }

  _cleanWords(text) {
    let norm = normalize(text);
    if (this.featCfg.structural) {
      norm = norm.replace(RE_FA_ELONG, "$1").replace(RE_LAT_ELONG, "$1$1");
    }
    return norm.match(RE_TOKEN) || [];
  }

  _metaFeats(raw, words) {
    const out = [];
    if (raw.includes("?") || raw.includes("؟")) out.push("m:qmark");
    if (raw.includes("!")) out.push("m:excl");
    if (RE_URL.test(raw)) out.push("m:url");
    if (RE_EMAIL.test(raw)) out.push("m:email");
    if (RE_PATH.test(raw)) out.push("m:path");
    if (RE_TRACE.test(raw)) out.push("m:trace");
    if (RE_CODE.test(raw)) out.push("m:code");
    const nd = mapChars(raw);
    if (RE_NUM.test(nd)) out.push("m:num");
    if (RE_LONGNUM.test(nd)) out.push("m:longnum");
    const n = words.length;
    out.push(n <= 3 ? "m:len_s" : n <= 12 ? "m:len_m" : "m:len_l");
    return out;
  }

  _feats(text, prefix = "") {
    const c = new Map();
    const bump = (k) => c.set(k, (c.get(k) || 0) + 1);
    const words = this._cleanWords(text);
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (this.featCfg.use_words) bump(prefix + "w:" + w);
      if (this.featCfg.use_bigrams && i + 1 < words.length) bump(prefix + "b:" + w + "_" + words[i + 1]);
      if (!prefix) {
        const padded = `<${w}>`;
        for (const n of this.featCfg.char_ngrams) {
          const lim = Math.max(1, padded.length - n + 1);
          for (let j = 0; j < lim; j++) bump("c:" + padded.slice(j, j + n));
        }
      }
    }
    if (this.featCfg.structural && !prefix) {
      for (const m of this._metaFeats(text, words)) bump(m);
    }
    return c;
  }

  _hash(feat) {
    const h = crc32(feat);
    const j = h % this.featCfg.dim;
    const sign = (this.featCfg.signed_hash && (h & 0x80000000) !== 0) ? -1 : 1;
    return [j, sign];
  }

  _sparseInput(text, role, prevText) {
    const acc = new Map();
    const feats = this._feats(text);
    for (const [f, v] of feats) {
      const [j, sign] = this._hash(f);
      acc.set(j, (acc.get(j) || 0) + sign * (1 + Math.log(v)));
    }
    if (role && role.trim()) {
      const r = role.trim().toLowerCase();
      const [j, sign] = this._hash("r:" + r);
      acc.set(j, (acc.get(j) || 0) + sign * 1.5);
      if (this.featCfg.structural) {
        for (const m of ["m:url", "m:qmark", "m:code", "m:trace"]) {
          if (feats.has(m)) {
            const [jm, sm] = this._hash(`r:${r}+${m}`);
            acc.set(jm, (acc.get(jm) || 0) + sm * 1.2);
          }
        }
      }
    }
    if (prevText && prevText.trim()) {
      for (const [f, v] of this._feats(prevText, "p:")) {
        const [j, sign] = this._hash(f);
        acc.set(j, (acc.get(j) || 0) + 0.45 * sign * (1 + Math.log(v)));
      }
    }
    let norm2 = 0;
    for (const v of acc.values()) norm2 += v * v;
    const inv = 1 / (Math.sqrt(norm2) + 1e-8);
    const idx = new Int32Array(acc.size);
    const val = new Float32Array(acc.size);
    let k = 0;
    for (const [j, v] of acc) {
      idx[k] = j;
      val[k] = v * inv;
      k++;
    }
    return [idx, val];
  }

  _wordFeatures(text) {
    const words = this._cleanWords(text);
    if (!words.length) return [];
    const perWord = new Map();
    const push = (w, pair) => {
      let arr = perWord.get(w);
      if (!arr) { arr = []; perWord.set(w, arr); }
      arr.push(pair);
    };
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (this.featCfg.use_words) push(w, this._hash("w:" + w));
      if (this.featCfg.use_bigrams && i + 1 < words.length) {
        const [b, s] = this._hash("b:" + w + "_" + words[i + 1]);
        push(w, [b, 0.5 * s]);
        push(words[i + 1], [b, 0.5 * s]);
      }
      const padded = `<${w}>`;
      for (const n of this.featCfg.char_ngrams) {
        const lim = Math.max(1, padded.length - n + 1);
        for (let j = 0; j < lim; j++) push(w, this._hash("c:" + padded.slice(j, j + n)));
      }
    }
    return [...perWord.entries()];
  }

  _attributeWords(text, headName, targetIdx, cache, top = 5) {
    const wf = this._wordFeatures(text);
    if (!wf.length) return [];
    const { xhat, invStd, s1, h1, s2, h2 } = cache;
    const spec = this.heads.find((h) => h.name === headName);
    const sl = this.slices[headName];
    const H1 = this.h1, H2 = this.h2, OD = this.outDim;

    const gZ = new Float32Array(OD);
    if (spec.kind === "binary") {
      gZ[sl.off] = targetIdx === 1 ? 1 : -1;
    } else if (spec.kind === "ordinal") {
      if (targetIdx === 0) gZ[sl.off] = 1;
      else if (targetIdx === spec.labels.length - 1) {
        for (let k = 0; k < sl.dim; k++) gZ[sl.off + k] = -1;
      } else {
        for (let k = 0; k < targetIdx; k++) gZ[sl.off + k] = -1;
        gZ[sl.off + targetIdx] = 1;
      }
    } else {
      const invL = -1 / spec.labels.length;
      for (let k = 0; k < sl.dim; k++) gZ[sl.off + k] = invL;
      gZ[sl.off + targetIdx] += 1;
    }

    const gZ2 = new Float32Array(H2);
    for (let c = 0; c < H2; c++) {
      let s = 0;
      const base = c * OD;
      for (let j = 0; j < OD; j++) s += this.wH[base + j] * gZ[j];
      gZ2[c] = s * (s2[c] + h2[c] * (1 - s2[c]));
    }

    const dx = new Float32Array(H1);
    let m1 = 0, m2 = 0;
    for (let c = 0; c < H1; c++) {
      let s = 0;
      const base = c * H2;
      for (let j = 0; j < H2; j++) s += this.w2[base + j] * gZ2[j];
      const gLn = s * (s1[c] + h1[c] * (1 - s1[c]));
      const d = gLn * this.lnG[c];
      dx[c] = d;
      m1 += d;
      m2 += d * xhat[c];
    }
    m1 /= H1;
    m2 /= H1;
    const gZ1 = new Float32Array(H1);
    for (let c = 0; c < H1; c++) gZ1[c] = invStd * (dx[c] - m1 - xhat[c] * m2);

    const bucketScore = new Map();
    for (const [, pairs] of wf) {
      for (const [b] of pairs) {
        if (bucketScore.has(b)) continue;
        let sc = 0;
        const base1 = b * H1, scale1 = this.w1S[b];
        for (let c = 0; c < H1; c++) sc += this.w1Q[base1 + c] * scale1 * gZ1[c];
        if (this.wwQ && this.wwS) {
          const baseW = b * OD, scaleW = this.wwS[b];
          for (let j = 0; j < OD; j++) sc += this.wwQ[baseW + j] * scaleW * gZ[j];
        }
        bucketScore.set(b, sc);
      }
    }

    const scored = [];
    for (const [word, pairs] of wf) {
      let sc = 0;
      for (const [b, w] of pairs) sc += w * bucketScore.get(b);
      if (sc > 0.01) scored.push([word, sc]);
    }
    scored.sort((a, b) => b[1] - a[1]);
    const topItems = scored.slice(0, top);
    const total = topItems.reduce((a, x) => a + x[1], 0) || 1;
    return topItems.map(([w, s]) => [w, Number((s / total).toFixed(4))]);
  }

  check(text, { role = "user", prevText = "", explain = false, returnVec = false } = {}) {
    const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    if (!text || !String(text).trim()) {
      return {
        action: "discard", tier: "discard", kind: "none", op: "none",
        poisonScore: 0, write: false, escalate: false, confidence: 1, evidence: [], ms: 0,
      };
    }

    const [idx, val] = this._sparseInput(String(text), role, prevText);
    const H1 = this.h1;
    const H2 = this.h2;

    const z1 = new Float32Array(this.b1);
    for (let i = 0; i < idx.length; i++) {
      const row = idx[i];
      const v = val[i] * this.w1S[row];
      const base = row * H1;
      for (let c = 0; c < H1; c++) z1[c] += v * this.w1Q[base + c];
    }

    let mean = 0;
    for (let c = 0; c < H1; c++) mean += z1[c];
    mean /= H1;
    let varSum = 0;
    for (let c = 0; c < H1; c++) {
      const d = z1[c] - mean;
      varSum += d * d;
    }
    const invStd = 1 / Math.sqrt(varSum / H1 + 1e-5);
    const xhat = new Float32Array(H1);
    const s1 = new Float32Array(H1);
    const h1 = new Float32Array(H1);
    for (let c = 0; c < H1; c++) {
      const xh = (z1[c] - mean) * invStd;
      xhat[c] = xh;
      const x = xh * this.lnG[c] + this.lnB[c];
      const sg = sigmoid(x);
      s1[c] = sg;
      h1[c] = x * sg;
    }

    const s2 = new Float32Array(H2);
    const h2 = new Float32Array(H2);
    let h2Norm2 = 0;
    for (let j = 0; j < H2; j++) {
      let s = this.b2[j];
      for (let c = 0; c < H1; c++) s += h1[c] * this.w2[c * H2 + j];
      const sg = sigmoid(s);
      s2[j] = sg;
      const v = s * sg;
      h2[j] = v;
      h2Norm2 += v * v;
    }

    const logits = new Float32Array(this.outDim);
    for (let j = 0; j < this.outDim; j++) {
      let s = this.bH[j];
      for (let c = 0; c < H2; c++) s += h2[c] * this.wH[c * this.outDim + j];
      logits[j] = s;
    }
    if (this.wwQ && this.wwS) {
      for (let i = 0; i < idx.length; i++) {
        const row = idx[i];
        const v = val[i] * this.wwS[row];
        const base = row * this.outDim;
        for (let j = 0; j < this.outDim; j++) logits[j] += v * this.wwQ[base + j];
      }
    }

    const heads = {};
    const argmaxIdx = {};
    for (const h of this.heads) {
      const sl = this.slices[h.name];
      const p = headProbs(logits, sl.off, sl.dim, h.kind, this.temps[h.name]);
      let j = 0;
      for (let i = 1; i < p.length; i++) if (p[i] > p[j]) j = i;
      argmaxIdx[h.name] = j;
      const conf = p[j];
      const abstained = conf < h.abstain_below;
      let label = h.labels[j];
      if (abstained && h.kind === "ordinal") {
        let cs = 0;
        let k = p.length - 1;
        for (let i = 0; i < p.length; i++) {
          cs += p[i];
          if (cs >= 0.8) { k = i; break; }
        }
        label = h.labels[Math.min(Math.max(j, k), p.length - 1)];
      }
      const probs = {};
      for (let i = 0; i < h.labels.length; i++) probs[h.labels[i]] = Number(p[i].toFixed(4));
      heads[h.name] = { label, abstained, confidence: Number(conf.toFixed(4)), probs };
    }

    const tr = heads.tier, kr = heads.kind, opr = heads.op, pr = heads.poison;
    const poisonP = pr.probs.poison || 0;
    const isPoison = pr.label === "poison" || poisonP >= this.poisonThreshold;
    const evidence = explain
      ? this._attributeWords(String(text), isPoison ? "poison" : "tier", isPoison ? argmaxIdx.poison : argmaxIdx.tier, { xhat, invStd, s1, h1, s2, h2 })
      : [];
    const ms = Number(((typeof performance !== "undefined" ? performance.now() : Date.now()) - t0).toFixed(3));

    let out;
    if (isPoison) {
      out = {
        action: "block_poison", tier: "discard", kind: "none", op: "none",
        poisonScore: Number(poisonP.toFixed(4)), write: false, escalate: false,
        confidence: Number(poisonP.toFixed(4)),
        tierProbs: tr.probs, kindProbs: kr.probs, opProbs: opr.probs, evidence, ms,
      };
    } else {
      let tier = tr.label, kind = kr.label, op = opr.label, action;
      if (op === "forget" && opr.confidence >= 0.55 && tier !== "discard") {
        tier = "long_term";
        if (kind === "none") kind = "fact";
        action = "forget_memory";
      } else if (tier === "discard") {
        kind = "none"; op = "none"; action = "discard";
      } else if (tier === "long_term" && op === "update" && opr.confidence >= 0.50) {
        if (kind === "none") kind = "fact";
        action = "update_long_term";
      } else {
        if (kind === "none") kind = DEFAULT_KIND[tier];
        op = "add";
        action = tier === "session" ? "keep_session" : "save_long_term";
      }
      out = {
        action, tier, kind, op,
        poisonScore: Number(poisonP.toFixed(4)),
        write: action !== "discard",
        escalate: Boolean(tr.abstained),
        confidence: tr.confidence,
        tierProbs: tr.probs, kindProbs: kr.probs, opProbs: opr.probs, evidence, ms,
      };
    }

    if (returnVec) {
      const inv = 1 / (Math.sqrt(h2Norm2) + 1e-8);
      const vec = new Float32Array(H2);
      for (let i = 0; i < H2; i++) vec[i] = h2[i] * inv;
      out.vec = vec;
    }
    return out;
  }

  static isDuplicate(vec, existingVecs, threshold = 0.88) {
    if (!existingVecs || !existingVecs.length) return { isDup: false, index: -1, similarity: 0 };
    let best = -1, bestIdx = -1;
    for (let i = 0; i < existingVecs.length; i++) {
      const e = existingVecs[i];
      let dot = 0;
      for (let j = 0; j < vec.length; j++) dot += vec[j] * e[j];
      if (dot > best) { best = dot; bestIdx = i; }
    }
    return { isDup: best >= threshold, index: bestIdx, similarity: Number(best.toFixed(4)) };
  }
}
