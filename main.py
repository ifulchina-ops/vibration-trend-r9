# Vibration trend classifier: log-space active split, Huber shape fits for onset.
import json, math

def med(xs):
 s = sorted(xs)
 n = len(s)
 return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) * 0.5

def actives(t, v):
 # log transform, split off a low inactive floor when a wide empty band exists
 y = [math.log(x) for x in v]
 n = len(y)
 srt = sorted(y)
 cut = None
 widest = 0.0
 for i in range(n - 1):
  gap = srt[i + 1] - srt[i]
  frac = (i + 1) / n
  if gap > widest and 0.03 <= frac <= 0.65:
   widest = gap
   cut = (srt[i] + srt[i + 1]) * 0.5
 if widest > 1.0:
  pts = [(t[i], y[i]) for i in range(n) if y[i] > cut]
 else:
  pts = list(zip(t, y))
 # drop isolated glitches: far from both neighbours that agree with each other
 kept = []
 m = len(pts)
 for i in range(m):
  if 0 < i < m - 1:
   a, b, c = pts[i - 1][1], pts[i][1], pts[i + 1][1]
   if abs(b - a) > 0.85 and abs(b - c) > 0.85 and abs(a - c) < 0.45:
    continue
  kept.append(pts[i])
 return kept

def slope(ts, ys):
 # Theil-Sen slope over a strided subsample
 n = len(ts)
 if n < 3:
  return 0.0
 step = 1 if n <= 40 else n // 40
 idx = list(range(0, n, step))
 vals = []
 for a in range(len(idx)):
  for b in range(a + 1, len(idx)):
   dt = ts[idx[b]] - ts[idx[a]]
   if dt > 0:
    vals.append((ys[idx[b]] - ys[idx[a]]) / dt)
 return med(vals) if vals else 0.0

class Fit:
 def __init__(self, ts, ys, sig):
  self.ts = ts
  self.ys = ys
  self.n = len(ts)
  self.sig = sig
  n = self.n
  # time-spacing weights so dense clusters do not dominate the fit
  self.wt = []
  for j in range(n):
   lo = ts[j - 1] if j > 0 else ts[j]
   hi = ts[j + 1] if j < n - 1 else ts[j]
   self.wt.append(max(0.2, (hi - lo) * 0.5))
  import bisect
  self._bisect = bisect
  # running medians from both ends for step/spike level estimates
  acc = []
  self.pre = [0.0] * (n + 1)
  for i in range(n):
   bisect.insort(acc, ys[i])
   m = len(acc)
   self.pre[i + 1] = acc[m // 2] if m % 2 else (acc[m // 2 - 1] + acc[m // 2]) * 0.5
  acc = []
  self.suf = [0.0] * (n + 1)
  for i in range(n - 1, -1, -1):
   bisect.insort(acc, ys[i])
   m = len(acc)
   self.suf[i] = acc[m // 2] if m % 2 else (acc[m // 2 - 1] + acc[m // 2]) * 0.5

 def rise(self):
  ts, ys, n = self.ts, self.ys, self.n
  d = 2 * self.sig
  dd = d * d
  wt = self.wt
  pw = (0.5, 1.0, 1.5, 2.0, 3.0)
  best = None
  grid = list(range(3, n - 4, 2))
  for i in grid:
   span = ts[-1] - ts[i]
   if span < 8 or ts[i - 1] - ts[0] < 6:
    continue
   for s in range(7):
    sw = sg = sy = sgg = sgy = 0.0
    gs = []
    for j in range(n):
     u = (ts[j] - ts[i]) / span
     if u < 0:
      u = 0.0
     if s < 5:
      g = u ** pw[s]
     elif s == 5:
      g = 0.5 * u if u < 0.5 else 0.25 + 0.75 * ((u - 0.5) / 0.5)
     else:
      g = 0.75 * (u / 0.5) if u < 0.5 else 0.75 + 0.25 * ((u - 0.5) / 0.5)
     gs.append(g)
     w = self.wt[j]
     sw += w
     sg += w * g
     sy += w * ys[j]
     sgg += w * g * g
     sgy += w * g * ys[j]
    det = sw * sgg - sg * sg
    if det <= 1e-12:
     continue
    amp = (sw * sgy - sg * sy) / det
    base = (sy - amp * sg) / sw
    if amp < 0.1:
     continue
    c = 0.0
    for j in range(n):
     r = ys[j] - base - amp * gs[j]
     if r < 0:
      r = -r
     c += wt[j] * (r * r if r <= d else 2 * d * r - dd)
    if best is None or c < best[0]:
     best = (c, i)
  if best is not None:
   # refine around the coarse winner on the odd offsets
   ctr = best[1]
   for i in (ctr - 1, ctr + 1):
    if i < 3 or i >= n - 4 or i in grid:
     continue
    span = ts[-1] - ts[i]
    if span < 8 or ts[i - 1] - ts[0] < 6:
     continue
    for s in range(7):
     sw = sg = sy = sgg = sgy = 0.0
     gs = []
     for j in range(n):
      u = (ts[j] - ts[i]) / span
      if u < 0:
       u = 0.0
      if s < 5:
       g = u ** pw[s]
      elif s == 5:
       g = 0.5 * u if u < 0.5 else 0.25 + 0.75 * ((u - 0.5) / 0.5)
      else:
       g = 0.75 * (u / 0.5) if u < 0.5 else 0.75 + 0.25 * ((u - 0.5) / 0.5)
      gs.append(g)
      w = self.wt[j]
      sw += w
      sg += w * g
      sy += w * ys[j]
      sgg += w * g * g
      sgy += w * g * ys[j]
     det = sw * sgg - sg * sg
     if det <= 1e-12:
      continue
     amp = (sw * sgy - sg * sy) / det
     base = (sy - amp * sg) / sw
     if amp < 0.1:
      continue
     c = 0.0
     for j in range(n):
      r = ys[j] - base - amp * gs[j]
      if r < 0:
       r = -r
      c += wt[j] * (r * r if r <= d else 2 * d * r - dd)
     if c < best[0]:
      best = (c, i)
  if best is None:
   return None, None
  i = best[1]
  return best[0], (ts[i - 1] + ts[i]) * 0.5

 def step(self):
  ts, ys, n = self.ts, self.ys, self.n
  bisect = self._bisect
  d = 2 * self.sig
  dd = d * d
  wt = self.wt
  best = None
  for i in range(3, n - 4):
   if ts[i - 1] - ts[0] < 6 or ts[-1] - ts[i] < 8:
    continue
   lo_level = self.pre[i]
   for ramp in (0.0, 3.0, 7.0, 14.0, 25.0):
    t_end = ts[i] + ramp
    r = bisect.bisect_left(ts, t_end)
    if n - r < 4:
     continue
    hi_level = self.suf[r]
    rise_amt = hi_level - lo_level
    if rise_amt < 0.08:
     continue
    c = 0.0
    for j in range(n):
     if j < i:
      p = lo_level
     elif ts[j] >= t_end:
      p = hi_level
     else:
      p = lo_level + rise_amt * (ts[j] - ts[i]) / max(1e-9, t_end - ts[i])
     r = ys[j] - p
     if r < 0:
      r = -r
     c += wt[j] * (r * r if r <= d else 2 * d * r - dd)
    c += ramp * self.sig * self.sig * 8
    if best is None or c < best[0]:
     best = (c, i)
  if best is None:
   return None, None
  i = best[1]
  return best[0], (ts[i - 1] + ts[i]) * 0.5

 def spike(self):
  ts, ys, n = self.ts, self.ys, self.n
  bisect = self._bisect
  d = 2 * self.sig
  dd = d * d
  wt = self.wt
  best = None
  for i in range(3, n - 6):
   if ts[i - 1] - ts[0] < 6:
    continue
   lo_level = self.pre[i]
   ends = set()
   for frac in (0.12, 0.25, 0.4, 0.6):
    e = i + max(3, int(frac * (n - i)))
    for j in (e, i + 3, i + 8, i + 20):
     if i + 3 <= j < n - 2:
      ends.add(j)
   if not ends:
    continue
   # median of the elevated stretch for each candidate end
   acc = []
   mid_level = {}
   for j in range(i + 1, n - 1):
    bisect.insort(acc, ys[j - 1])
    if j in ends:
     mid_level[j] = med(acc)
   for j in ends:
    top = mid_level[j]
    after = self.suf[j]
    amp = top - lo_level
    if amp < 0.2:
     continue
    c = 0.0
    width = max(1.0, (j - i) / 3)
    for k in range(n):
     if k < i:
      p = lo_level
     elif k < j:
      f = min(1.0, (k - i + 1) / width)
      p = lo_level + amp * f
     else:
      f = min(1.0, (k - j + 1) / width)
      p = top + (after - top) * f
     r = ys[k] - p
     if r < 0:
      r = -r
     c += wt[k] * (r * r if r <= d else 2 * d * r - dd)
    if best is None or c < best[0]:
     best = (c, i)
  if best is None:
   return None, None
  i = best[1]
  return best[0], (ts[i - 1] + ts[i]) * 0.5

def classify(t, v):
 pts = actives(t, v)
 if len(pts) < 15:
  return 'insufficient_data', None
 ct = [p[0] for p in pts]
 cy = [p[1] for p in pts]
 na = len(pts)
 if ct[-1] - ct[0] < 14:
  return 'insufficient_data', None
 # bin long series to at most 300 median bins for the model fits
 if na > 300:
  ts, ys = [], []
  for b in range(300):
   a = b * na // 300
   z = (b + 1) * na // 300
   if z > a:
    ts.append(med(ct[a:z]))
    ys.append(med(cy[a:z]))
 else:
  ts, ys = ct, cy
 n = len(ts)
 sm = [med(ys[max(0, i - 2):min(n, i + 3)]) for i in range(n)]
 dif = [abs(ys[i + 1] - ys[i]) for i in range(n - 1)]
 sig = max(0.02, 1.4826 * med(dif) / math.sqrt(2)) if dif else 0.05
 sdif = [abs(sm[i + 1] - sm[i]) for i in range(n - 1)]
 q = max(0.015, 1.4826 * med(sdif) / math.sqrt(2)) if sdif else 0.04
 fit = Fit(ts, ys, sig)
 # strongest mean-shift split (change-point scan)
 total = sum(ys)
 run = 0.0
 scan = None
 for k in range(1, n):
  run += ys[k - 1]
  if k < 6 or n - k < 5:
   continue
  stat = abs((total - run) / (n - k) - run / k) * math.sqrt(k * (n - k) / n)
  if scan is None or stat > scan[0]:
   scan = (stat, k)
 stat, k = scan
 pre_med = med(ys[:k])
 eff = med(ys[k:]) - pre_med
 tail_n = max(5, n // 6)
 tail_med = med(ys[-tail_n:])
 w_n = max(8, n // 3)
 tail_slope = slope(ts[-w_n:], ys[-w_n:])
 peak = max(sm)
 pk = sm.index(peak)
 se = q * math.sqrt(1.0 / max(1, k) + 1.0 / max(1, n - k)) * 1.5
 changed = eff > max(0.12, 2.5 * se) and stat > 2.8 * q
 if changed:
  # persistence: both halves after the split and the tail stay elevated
  half = k + (n - k) // 2
  persist = (med(ys[k:half]) - pre_med > 0.45 * eff
             and med(ys[half:]) - pre_med > 0.45 * eff
             and tail_med - pre_med > 0.5 * eff)
  if not persist:
   changed = False
 # rule C: a short elevated tail at the very end is not yet judgeable
 head = cy[:max(6, na - 8)]
 head_med = med(head)
 upper = med([y for y in head if y >= head_med]) + max(0.15, 2.5 * q)
 tail_idx = []
 i = na - 1
 while i >= 0 and cy[i] > upper:
  tail_idx.append(i)
  i -= 1
 tail_idx = tail_idx[::-1]
 rule_c = False
 if 2 <= len(tail_idx) <= 5 and i >= 5 and ct[-1] - (ct[i] + ct[tail_idx[0]]) * 0.5 < 7:
  before_max = max(cy[:i + 1])
  tail_avg = med([cy[j] for j in tail_idx])
  gap_days = ct[tail_idx[0]] - ct[i]
  decaying = cy[tail_idx[0]] >= cy[tail_idx[-1]] + 0.15
  if before_max < tail_avg - 0.12 and not (gap_days > 9 and decaying):
   rule_c = True
 if rule_c:
  # an earlier confirmed change still counts; otherwise insufficient data
  cut = tail_idx[0]
  earlier = False
  if cut >= 15 and ct[cut - 1] - ct[0] >= 14:
   sub_total = sum(cy[:cut])
   sub_run = 0.0
   sub_scan = None
   for a in range(1, cut):
    sub_run += cy[a - 1]
    if a < 6 or cut - a < 5:
     continue
    s2 = abs((sub_total - sub_run) / (cut - a) - sub_run / a) * math.sqrt(a * (cut - a) / cut)
    if sub_scan is None or s2 > sub_scan[0]:
     sub_scan = (s2, a)
   s2, a2 = sub_scan
   sub_eff = med(cy[a2:cut]) - med(cy[:a2])
   earlier = sub_eff > max(0.13, 3.0 * se) and s2 > 3.2 * q
  if not earlier:
   return 'insufficient_data', None
 # spike pre-check on the smoothed series, confirmed by the trapezoid fit
 if 6 <= pk < n - 3:
  base0 = med(sm[:max(6, n // 4)])
  hi_band = base0 + 0.6 * max(peak - base0, 0.01)
  left = pk
  while left > 0 and sm[left - 1] > hi_band:
   left -= 1
  pre_vals = ys[:left] if left >= 6 else ys[:pk]
  pre_med2 = med(pre_vals)
  upper_vals = [y for y in pre_vals if y >= pre_med2]
  ref = med(upper_vals) if upper_vals else pre_med2
  amp = peak - ref
  lo_band = ref + 0.3 * max(amp, 0.01)
  start = pk
  while start > left and sm[start - 1] > lo_band:
   start -= 1
  end = pk
  while end < n - 1 and sm[end + 1] > lo_band:
   end += 1
  dur = ts[end] - ts[start]
  width_pts = end - start + 1
  mid_band = ref + 0.5 * max(amp, 0.01)
  recovered = any(sm[j] < mid_band and sm[min(j + 1, n - 1)] < mid_band
                  and sm[min(j + 2, n - 1)] < mid_band for j in range(end, n))
  elev = med(sm[start:end + 1]) - ref
  tail_ratio = (tail_med - ref) / max(elev, 0.01)
  band45 = ref + 0.45 * max(amp, 0.01)
  end45 = pk
  while end45 < n - 1 and sm[end45 + 1] > band45:
   end45 += 1
  ends_early = end45 < n - max(3, n // 10)
  if amp > 0.25 and dur >= 2.5 and width_pts >= 3 and recovered and tail_ratio < 0.65 and ends_early:
   spike_cost, onset = fit.spike()
   step_cost, _ = fit.step()
   if spike_cost is not None and (step_cost is None or spike_cost < step_cost):
    thresh = ref + max(0.15 * amp, 1.2 * sig)
    for j in range(max(1, start - 12), start + 3):
     if sm[j] > thresh and med(sm[j:min(n, j + 5)]) > thresh:
      onset = (ts[j - 1] + ts[j]) * 0.5
      break
    near = min(range(na), key=lambda j: abs(ct[j] - onset))
    if na - near >= 7 and ct[-1] - ct[near] >= 7:
     return 'spike_recovery', onset
 if changed:
  drift_amt = tail_slope * max(1.0, ts[-1] - ts[-w_n])
  step_cost, step_onset = fit.step()
  rise_cost, rise_onset = fit.rise()
  is_rise = (rise_cost is not None and step_cost is not None
             and rise_cost < step_cost - 0.02 * step_cost
             and tail_slope > 0.0012 and drift_amt > 0.06)
  if is_rise:
   onset, label = rise_onset, 'sustained_rise'
  else:
   onset, label = step_onset, 'step_stable'
  if onset is None:
   onset = (ts[k - 1] + ts[k]) * 0.5
  near = min(range(na), key=lambda j: abs(ct[j] - onset))
  if na - near < 7 or ct[-1] - ct[near] < 7:
   return 'insufficient_data', None
  return label, onset
 return 'no_change', None

def run_one(inp, outp):
 with open(inp) as f:
  d = json.load(f)
 label, onset = classify(d['timestamps'], d['values'])
 with open(outp, 'w') as f:
  json.dump({'label': label, 'onset_time': onset}, f)

if __name__ == '__main__':
 import sys, os, glob
 if len(sys.argv) > 2:
  run_one(sys.argv[1], sys.argv[2])
 else:
  in_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
  out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
  os.makedirs(out_dir, exist_ok=True)
  for path in sorted(glob.glob(in_dir + '/*.in')):
   run_one(path, out_dir + '/' + os.path.basename(path)[:-3] + '.out')
