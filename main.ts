import fs from 'node:fs';
import path from 'node:path';

// ============================================================
// Nonogram solver (Make Fun: nonogram-solver-01-run-20261202)
// Plain JavaScript (valid as erasable TypeScript), no deps.
// Deterministic: no Math.random, no clock reads. Work budget
// is a pure operation counter (DP-cell units), never time.
//
// Strategy:
//   1. Complete line solver (forward/backward DP) + queue
//      propagation to fixpoint.
//   2. Probing (lookahead) with intersection: for candidate
//      unknown cells on the most constrained lines, try FILLED
//      and EMPTY on copies with propagation. A contradicting
//      value forces the other; when both survive, every cell
//      that takes the same value in both trials (and is still
//      unknown on the real grid) is forced to that value,
//      followed by propagation. Impact scores are also kept
//      for branching. Rounds repeat until nothing new is
//      forced or the phase quota is spent. Probing runs after
//      root propagation and, budget permitting, inside search
//      nodes (smaller quota per node).
//   3. DFS branching: whole-line placements when the most
//      constrained line has few placements; otherwise the
//      unknown cell with the best probing score (both values
//      force many cells), higher-impact value first; otherwise
//      marginal branching: the unknown cell whose filled
//      fraction (from row and column placement counting) is
//      most extreme (closest to 0 or 1), majority value first.
//   4. Placement counts are cached per line and only
//      recomputed for lines changed since the parent node or
//      touched by the last propagation.
// ============================================================

// ===== Anggaran kerja — KALIBRASI DI SINI =====
// Total unit kerja DP untuk SEMUA puzzle. Satu unit kira-kira
// satu sel tabel DP (posisi x indeks blok) yang diproses.
const WORK_BUDGET_TOTAL = 1800000000;
// Lantai jatah per puzzle untuk puzzle besar (area >= 1200).
const PER_PUZZLE_MIN = 300000000;
// Jika garis paling terbatas punya <= nilai ini penempatan valid,
// branch dengan meng-enumerasi semua penempatan garis itu.
const PLACEMENT_BRANCH_LIMIT = 24;
// Cap hitungan penempatan untuk heuristik (di atas ini dianggap "banyak").
const COUNT_CAP = 1000000;
// Maks sel yang di-probe dalam satu putaran probing di root.
// Besar karena intersection butuh cakupan luas; jatah fase root
// (PROBE_ROOT_BUDGET_FRACTION) yang membatasi total kerjanya.
const PROBE_CELLS_PER_ROUND = 2000;
// Maks sel yang di-probe dalam satu putaran probing di node search.
const PROBE_NODE_CELLS = 60;
// Fraksi jatah budget satu puzzle yang boleh dipakai fase probing root.
const PROBE_ROOT_BUDGET_FRACTION = 0.5;
// Fraksi jatah budget satu puzzle yang boleh dipakai probing di satu node.
const PROBE_NODE_BUDGET_FRACTION = 0.05;
// Probing di node search hanya sampai kedalaman ini.
const PROBE_SEARCH_MAX_DEPTH = 10;
// Probing di node search hanya bila sisa budget puzzle di atas fraksi ini.
const PROBE_SEARCH_MIN_REMAINING_FRACTION = 0.15;

const BUDGET_EXCEEDED = { budgetExceeded: true };
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- Parsing ----------
function parseClue(line) {
  if (line === undefined) return [];
  const t = line.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number).filter((x) => x > 0);
}

function parsePuzzle(text) {
  const lines = text.split(/\r?\n/);
  let idx = 0;
  while (idx < lines.length && lines[idx].trim() === '') idx++;
  const parts = lines[idx++].trim().split(/\s+/).map(Number);
  const W = parts[0];
  const H = parts[1];
  if (!Number.isInteger(W) || !Number.isInteger(H) || W <= 0 || H <= 0) {
    throw new Error('bad dimensions');
  }
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[idx++]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[idx++]));
  return { W, H, rowClues, colClues };
}

// ---------- Scratch buffers (reused, typed arrays) ----------
function makeScratch(W, H, rowClues, colClues) {
  const maxN = Math.max(W, H);
  let maxK = 1;
  for (const cl of rowClues) if (cl.length > maxK) maxK = cl.length;
  for (const cl of colClues) if (cl.length > maxK) maxK = cl.length;
  const stride = maxN + 1;
  const states = (maxK + 1) * stride;
  return {
    stride,
    fwd: new Uint8Array(states),
    bwd: new Uint8Array(states),
    wf: new Float64Array(states),
    wb: new Float64Array(states),
    prefEmpty: new Int32Array(maxN + 1),
    diffI: new Int32Array(maxN + 1),
    diffF: new Float64Array(maxN + 1),
    canEmpty: new Uint8Array(maxN),
    forced: new Int8Array(maxN),
    filledCounts: new Float64Array(maxN),
  };
}

function chargeWork(work, units) {
  work.used += units;
  if (work.used > work.limit) throw BUDGET_EXCEEDED;
}

// ---------- Line DP: forward/backward reachability ----------
// State (b, pos): blocks 0..b-1 placed, next cell to decide is pos,
// and cell pos-1 (if any) is empty (skipped cell or block separator).
// Transitions from (b, pos):
//   skip:  cell pos empty            -> (b, pos+1)
//   place: block b at pos..pos+len-1 -> (b+1, pos+len+1) (separator consumed)
//          or -> (b+1, n) if block ends exactly at n.
// Fills sc.fwd, sc.bwd, sc.prefEmpty. Returns false on contradiction.
function computeFB(grid, offset, stride, n, clues, sc, work) {
  const k = clues.length;
  chargeWork(work, (n + 1) * (k + 1) * 3 + n);
  const S = sc.stride;
  const fwd = sc.fwd;
  const bwd = sc.bwd;
  const prefEmpty = sc.prefEmpty;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    prefEmpty[i + 1] = prefEmpty[i] + (grid[offset + i * stride] === EMPTY ? 1 : 0);
  }
  const totalStates = (k + 1) * S;
  for (let i = 0; i < totalStates; i++) { fwd[i] = 0; bwd[i] = 0; }
  fwd[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      if (fwd[b * S + pos] === 0) continue;
      if (pos < n && grid[offset + pos * stride] !== FILLED) {
        fwd[b * S + pos + 1] = 1;
      }
      if (b < k) {
        const end = pos + clues[b];
        if (end <= n && prefEmpty[end] - prefEmpty[pos] === 0) {
          if (end === n) fwd[(b + 1) * S + n] = 1;
          else if (grid[offset + end * stride] !== FILLED) fwd[(b + 1) * S + end + 1] = 1;
        }
      }
    }
  }
  if (fwd[k * S + n] === 0) return false;
  bwd[k * S + n] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      if (pos === n) { bwd[b * S + n] = b === k ? 1 : 0; continue; }
      let ok = 0;
      if (grid[offset + pos * stride] !== FILLED && bwd[b * S + pos + 1] === 1) ok = 1;
      if (ok === 0 && b < k) {
        const end = pos + clues[b];
        if (end <= n && prefEmpty[end] - prefEmpty[pos] === 0) {
          if (end === n) { if (bwd[(b + 1) * S + n] === 1) ok = 1; }
          else if (grid[offset + end * stride] !== FILLED && bwd[(b + 1) * S + end + 1] === 1) ok = 1;
        }
      }
      bwd[b * S + pos] = ok;
    }
  }
  return true;
}

// Complete line solver: fills sc.forced[0..n-1] with FILLED/EMPTY for
// cells forced in every valid placement, UNKNOWN otherwise.
// Returns false on contradiction.
function lineForced(grid, offset, stride, n, clues, sc, work) {
  if (!computeFB(grid, offset, stride, n, clues, sc, work)) return false;
  const k = clues.length;
  const S = sc.stride;
  const fwd = sc.fwd;
  const bwd = sc.bwd;
  const prefEmpty = sc.prefEmpty;
  const diff = sc.diffI;
  const canEmpty = sc.canEmpty;
  const forced = sc.forced;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let i = 0; i < n; i++) canEmpty[i] = 0;
  // Cells that can be filled: covered by a block placement lying on
  // some full solution (reachable forward and completable backward).
  // The separator cell after such a block can be empty.
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      if (fwd[b * S + s] === 0) continue;
      const end = s + len;
      if (prefEmpty[end] - prefEmpty[s] !== 0) continue;
      let ok = false;
      if (end === n) ok = bwd[(b + 1) * S + n] === 1;
      else ok = grid[offset + end * stride] !== FILLED && bwd[(b + 1) * S + end + 1] === 1;
      if (!ok) continue;
      diff[s] += 1;
      diff[end] -= 1;
      if (end < n) canEmpty[end] = 1;
    }
  }
  // Cells that can be empty via a skip transition on some full solution.
  for (let b = 0; b <= k; b++) {
    for (let i = 0; i < n; i++) {
      if (fwd[b * S + i] === 1 && grid[offset + i * stride] !== FILLED && bwd[b * S + i + 1] === 1) {
        canEmpty[i] = 1;
      }
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    const cf = run > 0;
    const ce = canEmpty[i] === 1;
    if (!cf && !ce) return false;
    forced[i] = cf && !ce ? FILLED : (ce && !cf ? EMPTY : UNKNOWN);
  }
  return true;
}

// Number of valid placements of a line, capped at COUNT_CAP (heuristic).
function lineCount(grid, offset, stride, n, clues, sc, work) {
  const k = clues.length;
  chargeWork(work, (n + 1) * (k + 1) * 2 + n);
  const S = sc.stride;
  const wf = sc.wf;
  const prefEmpty = sc.prefEmpty;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    prefEmpty[i + 1] = prefEmpty[i] + (grid[offset + i * stride] === EMPTY ? 1 : 0);
  }
  const totalStates = (k + 1) * S;
  for (let i = 0; i < totalStates; i++) wf[i] = 0;
  wf[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      const cur = wf[b * S + pos];
      if (cur === 0) continue;
      if (pos < n && grid[offset + pos * stride] !== FILLED) {
        const idx = b * S + pos + 1;
        wf[idx] = Math.min(COUNT_CAP, wf[idx] + cur);
      }
      if (b < k) {
        const end = pos + clues[b];
        if (end <= n && prefEmpty[end] - prefEmpty[pos] === 0) {
          let idx = -1;
          if (end === n) idx = (b + 1) * S + n;
          else if (grid[offset + end * stride] !== FILLED) idx = (b + 1) * S + end + 1;
          if (idx >= 0) wf[idx] = Math.min(COUNT_CAP, wf[idx] + cur);
        }
      }
    }
  }
  return wf[k * S + n];
}

// Per-cell count of placements where the cell is filled (Float64,
// uncapped; total <= 2^n so no overflow). Fills sc.filledCounts,
// returns total number of placements. Used for marginal branching.
function lineCellFilledCounts(grid, offset, stride, n, clues, sc, work) {
  const k = clues.length;
  chargeWork(work, (n + 1) * (k + 1) * 3 + n);
  const S = sc.stride;
  const wf = sc.wf;
  const wb = sc.wb;
  const prefEmpty = sc.prefEmpty;
  const diffF = sc.diffF;
  const filledCounts = sc.filledCounts;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    prefEmpty[i + 1] = prefEmpty[i] + (grid[offset + i * stride] === EMPTY ? 1 : 0);
  }
  const totalStates = (k + 1) * S;
  for (let i = 0; i < totalStates; i++) { wf[i] = 0; wb[i] = 0; }
  wf[0] = 1;
  for (let pos = 0; pos <= n; pos++) {
    for (let b = 0; b <= k; b++) {
      const cur = wf[b * S + pos];
      if (cur === 0) continue;
      if (pos < n && grid[offset + pos * stride] !== FILLED) wf[b * S + pos + 1] += cur;
      if (b < k) {
        const end = pos + clues[b];
        if (end <= n && prefEmpty[end] - prefEmpty[pos] === 0) {
          if (end === n) wf[(b + 1) * S + n] += cur;
          else if (grid[offset + end * stride] !== FILLED) wf[(b + 1) * S + end + 1] += cur;
        }
      }
    }
  }
  wb[k * S + n] = 1;
  for (let pos = n; pos >= 0; pos--) {
    for (let b = k; b >= 0; b--) {
      if (pos === n) { wb[b * S + n] = b === k ? 1 : 0; continue; }
      let sum = 0;
      if (grid[offset + pos * stride] !== FILLED) sum += wb[b * S + pos + 1];
      if (b < k) {
        const end = pos + clues[b];
        if (end <= n && prefEmpty[end] - prefEmpty[pos] === 0) {
          if (end === n) sum += wb[(b + 1) * S + n];
          else if (grid[offset + end * stride] !== FILLED) sum += wb[(b + 1) * S + end + 1];
        }
      }
      wb[b * S + pos] = sum;
    }
  }
  const total = wf[k * S + n];
  for (let i = 0; i <= n; i++) diffF[i] = 0;
  for (let b = 0; b < k; b++) {
    const len = clues[b];
    for (let s = 0; s + len <= n; s++) {
      const w = wf[b * S + s];
      if (w === 0) continue;
      const end = s + len;
      if (prefEmpty[end] - prefEmpty[s] !== 0) continue;
      let suffix = 0;
      if (end === n) suffix = wb[(b + 1) * S + n];
      else if (grid[offset + end * stride] !== FILLED) suffix = wb[(b + 1) * S + end + 1];
      if (suffix === 0) continue;
      const contrib = w * suffix;
      diffF[s] += contrib;
      diffF[end] -= contrib;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) { run += diffF[i]; filledCounts[i] = run; }
  return total;
}

// Enumerate all valid placements of a line (up to limit), deterministic
// order (place-block-first at each position). Each result is an
// Int8Array(n) of FILLED/EMPTY.
function enumeratePlacements(grid, offset, stride, n, clues, sc, work, limit) {
  const results = [];
  if (!computeFB(grid, offset, stride, n, clues, sc, work)) return results;
  const k = clues.length;
  const S = sc.stride;
  const bwd = sc.bwd;
  const prefEmpty = sc.prefEmpty;
  const starts = new Array(k).fill(0);
  function gen(b, pos) {
    if (results.length >= limit) return;
    if (b === k) {
      const line = new Int8Array(n).fill(EMPTY);
      for (let j = 0; j < k; j++) {
        for (let t = starts[j]; t < starts[j] + clues[j]; t++) line[t] = FILLED;
      }
      results.push(line);
      return;
    }
    if (bwd[b * S + pos] === 0) return;
    const end = pos + clues[b];
    if (end <= n && prefEmpty[end] - prefEmpty[pos] === 0) {
      if (end === n) {
        if (bwd[(b + 1) * S + n] === 1) { starts[b] = pos; gen(b + 1, n); }
      } else if (grid[offset + end * stride] !== FILLED && bwd[(b + 1) * S + end + 1] === 1) {
        starts[b] = pos;
        gen(b + 1, end + 1);
      }
    }
    if (results.length >= limit) return;
    if (pos < n && grid[offset + pos * stride] !== FILLED && bwd[b * S + pos + 1] === 1) {
      gen(b, pos + 1);
    }
  }
  gen(0, 0);
  return results;
}

// ---------- Propagation (work queue of rows/cols) ----------
// seed === null -> all lines; else {rows: [...], cols: [...]}.
// dirty (optional) = {rows: Uint8Array(H), cols: Uint8Array(W)} marking
// every line that contains at least one cell changed by this call.
// Returns the number of newly determined cells, or -1 on contradiction.
function propagate(grid, ctx, seed, dirty) {
  const W = ctx.W;
  const H = ctx.H;
  const rowClues = ctx.rowClues;
  const colClues = ctx.colClues;
  const sc = ctx.sc;
  const work = ctx.work;
  const queue = [];
  const inQ = new Uint8Array(H + W);
  let newlySet = 0;
  function enqueue(id) {
    if (inQ[id] === 0) { inQ[id] = 1; queue.push(id); }
  }
  if (seed === null) {
    for (let r = 0; r < H; r++) enqueue(r);
    for (let c = 0; c < W; c++) enqueue(H + c);
  } else {
    for (const r of seed.rows) enqueue(r);
    for (const c of seed.cols) enqueue(H + c);
  }
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++];
    inQ[id] = 0;
    if (id < H) {
      const r = id;
      if (!lineForced(grid, r * W, 1, W, rowClues[r], sc, work)) return -1;
      for (let c = 0; c < W; c++) {
        const fv = sc.forced[c];
        if (fv === UNKNOWN) continue;
        const idx = r * W + c;
        if (grid[idx] === UNKNOWN) {
          grid[idx] = fv;
          newlySet++;
          if (dirty !== null) { dirty.rows[r] = 1; dirty.cols[c] = 1; }
          enqueue(H + c);
        } else if (grid[idx] !== fv) return -1;
      }
    } else {
      const c = id - H;
      if (!lineForced(grid, c, W, H, colClues[c], sc, work)) return -1;
      for (let r = 0; r < H; r++) {
        const fv = sc.forced[r];
        if (fv === UNKNOWN) continue;
        const idx = r * W + c;
        if (grid[idx] === UNKNOWN) {
          grid[idx] = fv;
          newlySet++;
          if (dirty !== null) { dirty.rows[r] = 1; dirty.cols[c] = 1; }
          enqueue(r);
        } else if (grid[idx] !== fv) return -1;
      }
    }
  }
  return newlySet;
}

function isSolved(grid) {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

// ---------- Placement-count cache ----------
// counts.row[r] / counts.col[c] hold the (capped) number of valid
// placements of that line for the grid state they were computed on;
// NaN means "invalid, recompute". A child node inherits a copy of its
// parent's cache; lines containing changed cells are invalidated, so
// only changed/touched lines are ever recomputed.
function makeCounts(W, H) {
  return {
    row: new Float64Array(H).fill(NaN),
    col: new Float64Array(W).fill(NaN),
  };
}

function copyCounts(counts) {
  return { row: counts.row.slice(), col: counts.col.slice() };
}

function invalidateCounts(counts, dirty) {
  for (let r = 0; r < dirty.rows.length; r++) {
    if (dirty.rows[r] === 1) counts.row[r] = NaN;
  }
  for (let c = 0; c < dirty.cols.length; c++) {
    if (dirty.cols[c] === 1) counts.col[c] = NaN;
  }
}

function getLineCount(grid, ctx, counts, isRow, index) {
  const cache = isRow ? counts.row : counts.col;
  let v = cache[index];
  if (Number.isNaN(v)) {
    v = isRow
      ? lineCount(grid, index * ctx.W, 1, ctx.W, ctx.rowClues[index], ctx.sc, ctx.work)
      : lineCount(grid, index, ctx.W, ctx.H, ctx.colClues[index], ctx.sc, ctx.work);
    cache[index] = v;
  }
  return v;
}

function lineHasUnknown(grid, ctx, isRow, index) {
  const W = ctx.W;
  const H = ctx.H;
  if (isRow) {
    for (let c = 0; c < W; c++) if (grid[index * W + c] === UNKNOWN) return true;
  } else {
    for (let r = 0; r < H; r++) if (grid[r * W + index] === UNKNOWN) return true;
  }
  return false;
}

// Pick the line with the fewest valid placements > 1 (most constrained),
// using the count cache.
function chooseBranch(grid, ctx, counts) {
  const W = ctx.W;
  const H = ctx.H;
  let best = null;
  let bestCount = Infinity;
  for (let r = 0; r < H; r++) {
    if (!lineHasUnknown(grid, ctx, true, r)) continue;
    const cnt = getLineCount(grid, ctx, counts, true, r);
    if (cnt > 1 && cnt < bestCount) {
      bestCount = cnt;
      best = { isRow: true, index: r, count: cnt };
      if (cnt === 2) return best;
    }
  }
  for (let c = 0; c < W; c++) {
    if (!lineHasUnknown(grid, ctx, false, c)) continue;
    const cnt = getLineCount(grid, ctx, counts, false, c);
    if (cnt > 1 && cnt < bestCount) {
      bestCount = cnt;
      best = { isRow: false, index: c, count: cnt };
      if (cnt === 2) return best;
    }
  }
  return best;
}

// ---------- Probing (lookahead) ----------
// Try one value for one cell on a copy of the grid and propagate.
// Returns {ok, impact, grid}: ok=false on contradiction; impact =
// number of cells that become determined (the probed cell itself
// included); grid = the propagated trial grid (for intersection).
// All line solves inside are charged to the same work budget.
function probeCellValue(grid, ctx, pos, value) {
  const g2 = grid.slice();
  g2[pos] = value;
  const r = (pos / ctx.W) | 0;
  const c = pos % ctx.W;
  const n = propagate(g2, ctx, { rows: [r], cols: [c] }, null);
  if (n < 0) return { ok: false, impact: 0, grid: null };
  return { ok: true, impact: n + 1, grid: g2 };
}

// Candidate cells for probing: unknown cells on the lines with the
// fewest valid placements (ascending, deterministic tie-breaks),
// deduplicated, capped at maxCells.
function collectProbeCandidates(grid, ctx, counts, maxCells) {
  const W = ctx.W;
  const H = ctx.H;
  const lines = [];
  for (let r = 0; r < H; r++) {
    if (lineHasUnknown(grid, ctx, true, r)) {
      lines.push({ count: getLineCount(grid, ctx, counts, true, r), isRow: true, index: r });
    }
  }
  for (let c = 0; c < W; c++) {
    if (lineHasUnknown(grid, ctx, false, c)) {
      lines.push({ count: getLineCount(grid, ctx, counts, false, c), isRow: false, index: c });
    }
  }
  lines.sort((a, b) => {
    if (a.count !== b.count) return a.count - b.count;
    if (a.isRow !== b.isRow) return a.isRow ? -1 : 1;
    return a.index - b.index;
  });
  const seen = new Uint8Array(W * H);
  const cells = [];
  for (const line of lines) {
    const n = line.isRow ? W : H;
    for (let i = 0; i < n; i++) {
      const pos = line.isRow ? line.index * W + i : i * W + line.index;
      if (grid[pos] === UNKNOWN && seen[pos] === 0) {
        seen[pos] = 1;
        cells.push(pos);
        if (cells.length >= maxCells) return cells;
      }
    }
  }
  return cells;
}

// One probing round over up to maxCells candidate cells. A value that
// contradicts forces the other value on the real grid (plus
// propagation). When both values survive, the INTERSECTION step
// forces every cell that takes the same value in both trials (and is
// still unknown on the real grid), followed by propagation. Cells
// where both values survive also get an impact score. Stops early
// when work.used reaches stopAtUsed.
// Returns {forced, scores, contradiction}; forced counts every cell
// newly determined on the real grid by this round (direct forcing,
// intersection, and the propagation that follows them is not counted
// separately — any positive count triggers another round).
function probeRound(grid, ctx, counts, maxCells, stopAtUsed) {
  const W = ctx.W;
  const H = ctx.H;
  const work = ctx.work;
  const candidates = collectProbeCandidates(grid, ctx, counts, maxCells);
  const scores = [];
  let forced = 0;
  const dirty = { rows: new Uint8Array(H), cols: new Uint8Array(W) };
  for (const pos of candidates) {
    if (grid[pos] !== UNKNOWN) continue;
    if (work.used >= stopAtUsed) break;
    const r = (pos / W) | 0;
    const c = pos % W;
    const pf = probeCellValue(grid, ctx, pos, FILLED);
    if (!pf.ok) {
      grid[pos] = EMPTY;
      dirty.rows[r] = 1;
      dirty.cols[c] = 1;
      if (propagate(grid, ctx, { rows: [r], cols: [c] }, dirty) < 0) {
        invalidateCounts(counts, dirty);
        return { forced, scores, contradiction: true };
      }
      forced++;
      continue;
    }
    if (work.used >= stopAtUsed) break;
    const pe = probeCellValue(grid, ctx, pos, EMPTY);
    if (!pe.ok) {
      grid[pos] = FILLED;
      dirty.rows[r] = 1;
      dirty.cols[c] = 1;
      if (propagate(grid, ctx, { rows: [r], cols: [c] }, dirty) < 0) {
        invalidateCounts(counts, dirty);
        return { forced, scores, contradiction: true };
      }
      forced++;
      continue;
    }
    scores.push({ pos, impactF: pf.impact, impactE: pe.impact });
    // Intersection: cells determined identically by both trials are
    // forced on the real grid. The scan costs O(area); charge it.
    chargeWork(work, W * H);
    const gf = pf.grid;
    const ge = pe.grid;
    const seedRows = [];
    const seedCols = [];
    const seenRow = new Uint8Array(H);
    const seenCol = new Uint8Array(W);
    let interForced = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = gf[i];
      if (v !== UNKNOWN && v === ge[i]) {
        grid[i] = v;
        interForced++;
        const rr = (i / W) | 0;
        const cc = i % W;
        dirty.rows[rr] = 1;
        dirty.cols[cc] = 1;
        if (seenRow[rr] === 0) { seenRow[rr] = 1; seedRows.push(rr); }
        if (seenCol[cc] === 0) { seenCol[cc] = 1; seedCols.push(cc); }
      }
    }
    if (interForced > 0) {
      forced += interForced;
      if (propagate(grid, ctx, { rows: seedRows, cols: seedCols }, dirty) < 0) {
        invalidateCounts(counts, dirty);
        return { forced, scores, contradiction: true };
      }
    }
  }
  invalidateCounts(counts, dirty);
  return { forced, scores, contradiction: false };
}

// Repeat probing rounds until a round forces nothing new, the grid is
// solved, or the phase quota (stopAtUsed) is spent. Returns the scores
// of the last round (for branching) and a contradiction flag.
function probePhase(grid, ctx, counts, maxCellsPerRound, stopAtUsed) {
  let scores = [];
  while (true) {
    const res = probeRound(grid, ctx, counts, maxCellsPerRound, stopAtUsed);
    scores = res.scores;
    if (res.contradiction) return { scores, contradiction: true };
    if (res.forced === 0) break;
    if (ctx.work.used >= stopAtUsed) break;
    if (isSolved(grid)) break;
  }
  return { scores, contradiction: false };
}

// Best branching cell from probing scores: maximize the smaller of the
// two impacts (both branches force many cells), then the sum, then the
// lowest position. The higher-impact value is tried first (FILLED on a
// tie). Returns null when no scored cell is still unknown.
function pickProbeBranch(scores, grid) {
  let best = null;
  for (const s of scores) {
    if (grid[s.pos] !== UNKNOWN) continue;
    const mn = Math.min(s.impactF, s.impactE);
    const sum = s.impactF + s.impactE;
    if (best === null || mn > best.mn ||
        (mn === best.mn && (sum > best.sum || (sum === best.sum && s.pos < best.pos)))) {
      best = { pos: s.pos, impactF: s.impactF, impactE: s.impactE, mn, sum };
    }
  }
  if (best === null) return null;
  const firstVal = best.impactF >= best.impactE ? FILLED : EMPTY;
  const secondVal = firstVal === FILLED ? EMPTY : FILLED;
  return { pos: best.pos, firstVal, secondVal };
}

// Marginal branching cell: for every line, compute the fraction of
// valid placements in which each cell is filled (forward/backward
// counting DP). For an unknown cell, combine its row and column
// fractions and take the most extreme one: score = min over the two
// lines of min(frac, 1-frac). The cell with the smallest score (most
// lopsided marginal, deterministic tie-break by position) is chosen;
// the majority value by the average of the two fractions goes first.
// Returns null when no unknown cell exists.
function pickMarginalBranch(grid, ctx) {
  const W = ctx.W;
  const H = ctx.H;
  const rowFrac = new Float64Array(W * H);
  const colFrac = new Float64Array(W * H);
  for (let r = 0; r < H; r++) {
    const total = lineCellFilledCounts(grid, r * W, 1, W, ctx.rowClues[r], ctx.sc, ctx.work);
    for (let c = 0; c < W; c++) {
      rowFrac[r * W + c] = total > 0 ? ctx.sc.filledCounts[c] / total : 0.5;
    }
  }
  for (let c = 0; c < W; c++) {
    const total = lineCellFilledCounts(grid, c, W, H, ctx.colClues[c], ctx.sc, ctx.work);
    for (let r = 0; r < H; r++) {
      colFrac[r * W + c] = total > 0 ? ctx.sc.filledCounts[r] / total : 0.5;
    }
  }
  let bestPos = -1;
  let bestScore = Infinity;
  let bestAvg = 0.5;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const rf = rowFrac[i];
    const cf = colFrac[i];
    const score = Math.min(Math.min(rf, 1 - rf), Math.min(cf, 1 - cf));
    if (score < bestScore) {
      bestScore = score;
      bestPos = i;
      bestAvg = (rf + cf) / 2;
    }
  }
  if (bestPos === -1) return null;
  const firstVal = bestAvg >= 0.5 ? FILLED : EMPTY;
  const secondVal = firstVal === FILLED ? EMPTY : FILLED;
  return { pos: bestPos, firstVal, secondVal };
}

// ---------- DFS search with propagation at every node ----------
// scoresHint: probing scores already computed for this grid state
// (used at depth 0, where the root probing phase already ran).
function search(grid, ctx, seed, counts, depth, scoresHint) {
  const W = ctx.W;
  const H = ctx.H;
  const work = ctx.work;
  const dirty = { rows: new Uint8Array(H), cols: new Uint8Array(W) };
  if (propagate(grid, ctx, seed, dirty) < 0) return null;
  invalidateCounts(counts, dirty);
  if (isSolved(grid)) return grid;

  let scores = scoresHint || null;
  if (depth >= 1 && depth <= PROBE_SEARCH_MAX_DEPTH) {
    const remaining = work.limit - work.used;
    if (remaining > ctx.puzzleBudget * PROBE_SEARCH_MIN_REMAINING_FRACTION) {
      const reserve = Math.floor(ctx.puzzleBudget * PROBE_SEARCH_MIN_REMAINING_FRACTION);
      const stopAt = Math.min(
        work.limit - reserve,
        work.used + Math.floor(ctx.puzzleBudget * PROBE_NODE_BUDGET_FRACTION),
      );
      const pr = probePhase(grid, ctx, counts, PROBE_NODE_CELLS, stopAt);
      if (pr.contradiction) return null;
      scores = pr.scores;
      if (isSolved(grid)) return grid;
    }
  }

  const branch = chooseBranch(grid, ctx, counts);

  if (branch !== null && branch.count <= PLACEMENT_BRANCH_LIMIT) {
    const isRow = branch.isRow;
    const idx = branch.index;
    const n = isRow ? W : H;
    const clues = isRow ? ctx.rowClues[idx] : ctx.colClues[idx];
    const offset = isRow ? idx * W : idx;
    const stride = isRow ? 1 : W;
    // Branch on whole-line placements.
    const placements = enumeratePlacements(grid, offset, stride, n, clues, ctx.sc, work, PLACEMENT_BRANCH_LIMIT);
    for (const line of placements) {
      const g2 = grid.slice();
      const childCounts = copyCounts(counts);
      const childDirty = { rows: new Uint8Array(H), cols: new Uint8Array(W) };
      const seedRows = [];
      const seedCols = [];
      for (let i = 0; i < n; i++) {
        const pos = offset + i * stride;
        if (g2[pos] === UNKNOWN) {
          g2[pos] = line[i];
          const rr = isRow ? idx : i;
          const cc = isRow ? i : idx;
          childDirty.rows[rr] = 1;
          childDirty.cols[cc] = 1;
          if (isRow) seedCols.push(i); else seedRows.push(i);
        }
      }
      if (isRow) childDirty.rows[idx] = 1; else childDirty.cols[idx] = 1;
      invalidateCounts(childCounts, childDirty);
      const res = search(g2, ctx, { rows: seedRows, cols: seedCols }, childCounts, depth + 1, null);
      if (res !== null) return res;
    }
    return null;
  }

  // Branch on the unknown cell with the best probing score, when
  // probing ran at this node (or at the root for depth 0).
  if (scores !== null && scores.length > 0) {
    const pb = pickProbeBranch(scores, grid);
    if (pb !== null) {
      const cellRow = (pb.pos / W) | 0;
      const cellCol = pb.pos % W;
      for (const val of [pb.firstVal, pb.secondVal]) {
        const g2 = grid.slice();
        g2[pb.pos] = val;
        const childCounts = copyCounts(counts);
        childCounts.row[cellRow] = NaN;
        childCounts.col[cellCol] = NaN;
        const res = search(g2, ctx, { rows: [cellRow], cols: [cellCol] }, childCounts, depth + 1, null);
        if (res !== null) return res;
      }
      return null;
    }
  }

  // Fallback: marginal branching — the unknown cell whose filled
  // fraction (row and column placement counting) is most extreme,
  // majority value first.
  const mb = pickMarginalBranch(grid, ctx);
  if (mb === null) return null;
  const cellRow = (mb.pos / W) | 0;
  const cellCol = mb.pos % W;
  for (const val of [mb.firstVal, mb.secondVal]) {
    const g2 = grid.slice();
    g2[mb.pos] = val;
    const childCounts = copyCounts(counts);
    childCounts.row[cellRow] = NaN;
    childCounts.col[cellCol] = NaN;
    const res = search(g2, ctx, { rows: [cellRow], cols: [cellCol] }, childCounts, depth + 1, null);
    if (res !== null) return res;
  }
  return null;
}

function solvePuzzle(puzzle, work) {
  const W = puzzle.W;
  const H = puzzle.H;
  const grid = new Int8Array(W * H);
  const sc = makeScratch(W, H, puzzle.rowClues, puzzle.colClues);
  const puzzleStartUsed = work.used;
  const puzzleBudget = Math.max(1, work.limit - work.used);
  const ctx = {
    W, H,
    rowClues: puzzle.rowClues,
    colClues: puzzle.colClues,
    sc, work,
    puzzleStartUsed,
    puzzleBudget,
  };
  const counts = makeCounts(W, H);
  // `grid` only ever receives forced assignments (root propagation,
  // probing-forced cells, node propagation on the root state), so it
  // stays consistent at every point. If the budget exception unwinds
  // the search, this root-propagated (+ probing-forced) grid is what
  // gets written out; every instance always yields valid-format output.
  try {
    if (propagate(grid, ctx, null, null) < 0) return grid;
    if (isSolved(grid)) return grid;
    // Probing phase at the root, capped at its share of the puzzle budget.
    const rootStopAt = puzzleStartUsed + Math.floor(puzzleBudget * PROBE_ROOT_BUDGET_FRACTION);
    const pr = probePhase(grid, ctx, counts, PROBE_CELLS_PER_ROUND, rootStopAt);
    if (pr.contradiction) return grid;
    if (isSolved(grid)) return grid;
    const res = search(grid, ctx, { rows: [], cols: [] }, counts, 0, pr.scores);
    if (res !== null) return res;
    return grid;
  } catch (e) {
    if (e === BUDGET_EXCEEDED) return grid;
    throw e;
  }
}

// ---------- Main ----------
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  let ids = [];
  try {
    ids = fs.readdirSync(inputDir, { withFileTypes: true })
      .filter((e) => e.isDirectory())
      .map((e) => e.name)
      .sort();
  } catch (e) {
    ids = [];
  }
  const puzzles = [];
  for (const id of ids) {
    const file = path.join(inputDir, id, 'puzzle.txt');
    let text;
    try { text = fs.readFileSync(file, 'utf8'); } catch (e) { continue; }
    try {
      const p = parsePuzzle(text);
      puzzles.push({ id, W: p.W, H: p.H, rowClues: p.rowClues, colClues: p.colClues, area: p.W * p.H });
    } catch (e) { continue; }
  }
  // Smallest area first (ties by id) so easy puzzles finish first.
  puzzles.sort((a, b) => (a.area - b.area) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  let remainingArea = 0;
  for (const p of puzzles) remainingArea += p.area;
  const work = { used: 0, limit: WORK_BUDGET_TOTAL };
  for (const p of puzzles) {
    // Per-puzzle share of the remaining global budget, proportional
    // to area; unused budget from earlier puzzles carries over.
    const remainingBudget = Math.max(0, WORK_BUDGET_TOTAL - work.used);
    let share = remainingArea > 0 ? Math.floor((remainingBudget * p.area) / remainingArea) : remainingBudget;
    if (p.area >= 1200) share = Math.min(remainingBudget, Math.max(share, PER_PUZZLE_MIN));
    work.limit = work.used + share;
    let grid;
    try {
      grid = solvePuzzle(p, work);
    } catch (e) {
      grid = new Int8Array(p.W * p.H);
    }
    remainingArea -= p.area;
    const outDir = path.join(outputDir, p.id);
    fs.mkdirSync(outDir, { recursive: true });
    let out = '';
    for (let r = 0; r < p.H; r++) {
      let row = '';
      for (let c = 0; c < p.W; c++) row += grid[r * p.W + c] === FILLED ? '#' : '.';
      out += row + '\n';
    }
    fs.writeFileSync(path.join(outDir, 'solution.txt'), out);
  }
}

main();
