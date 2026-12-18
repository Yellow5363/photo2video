//! 依拍攝時間設每秒張數。
//!
//! 連拍不一定一路同速：Sony A9 III 每秒 120 張只撐一秒多，之後自動降到每秒 20 張。
//! 整支影片用同一個張數播，降速那一刻鳥的動作會突然快好幾倍。這裡讀每張照片的
//! 拍攝時間（EXIF，到毫秒），照實際間隔換算每張該停多久，讓全片以同一個倍數放慢。
//!
//! 輸出成 JPG 時 EXIF 常被拿掉；這時依檔名到原始檔資料夾讀（使用者指定，
//! 或自動在旁邊的資料夾裡找同檔名、有拍攝時間的）。

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

/// 兩張相隔超過這麼久就不當作同一串連拍的間隔（多半是兩串之間停下來），
/// 那一張改看前後幾張的間隔
const MAX_GAP: f64 = 2.0;

/// 判斷「現在拍多快」時看前後各幾張間隔的中位數（只拿來分段）
const LOCAL: usize = 4;

/// 前後中位數差不到這個比例，算同一段（同一個連拍速度）
const SAME_RATE: f64 = 0.3;

/// 拍攝時間的小數常被量化（Sony 每秒 120 張的 8.33 毫秒記成 3、8、9、14 毫秒），
/// 同一段裡跟中位數差不到這麼多（或中位數的一半）的都算量化誤差
const JITTER: f64 = 0.015;

/// 放慢倍數的範圍（1＝跟實際一樣快）
pub const SLOW_MIN: f32 = 0.5;
pub const SLOW_MAX: f32 = 100.0;

/// 讀一張照片的拍攝時間（秒；把 EXIF 的當地時間換成一個連續的秒數，只拿來相減）。
/// 支援 JPEG 與 TIFF 架構的檔案（TIFF、Sony ARW、Nikon NEF、DNG…）。
/// 只認「原始拍攝時間」（沒有才用數位化時間），不用「修改時間」——
/// 輸出過的 JPG 那個欄位是輸出當下的時間，拿來算間隔會全錯
pub fn capture_time(path: &Path) -> Option<f64> {
    let read = |limit: u64| -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        std::fs::File::open(path).ok()?.take(limit).read_to_end(&mut buf).ok()?;
        Some(buf)
    };
    // JPEG 的 EXIF 在最前面、最多 64KB，先讀一小段就夠
    const HEAD: u64 = 128 << 10;
    let buf = read(HEAD)?;
    if buf.starts_with(&[0xFF, 0xD8]) {
        let seg = crate::jpeg_exif_segment(&buf)?;
        // FF E1、長度兩個位元組、"Exif\0\0" 之後才是 TIFF 檔頭
        return tiff_capture_time(seg.get(10..)?);
    }
    if buf.starts_with(b"II*\0") || buf.starts_with(b"MM\0*") {
        // RAW 的 EXIF 區有時放得比較後面，第一段不夠就多讀一些再試
        return tiff_capture_time(&buf).or_else(|| {
            if buf.len() as u64 == HEAD {
                tiff_capture_time(&read(8 << 20)?)
            } else {
                None
            }
        });
    }
    None
}

/// 從 TIFF 結構（EXIF 的本體）讀原始拍攝時間＋小數秒
fn tiff_capture_time(t: &[u8]) -> Option<f64> {
    let le = match t.get(0..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |o: usize| -> Option<u16> {
        let b = t.get(o..o + 2)?;
        Some(if le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b: [u8; 4] = t.get(o..o + 4)?.try_into().ok()?;
        Some(if le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    };
    // 某個 IFD 裡某個欄位的 (個數, 值的位置)；值不超過 4 個位元組時就放在欄位本身裡
    let find = |ifd: usize, tag: u16| -> Option<(usize, usize)> {
        let n = u16_at(ifd)? as usize;
        for k in 0..n.min(1024) {
            let e = ifd + 2 + k * 12;
            if u16_at(e)? != tag {
                continue;
            }
            let unit = match u16_at(e + 2)? {
                3 | 8 => 2,
                4 | 9 | 11 | 13 => 4,
                5 | 10 | 12 => 8,
                _ => 1,
            };
            let cnt = u32_at(e + 4)? as usize;
            let pos = if cnt * unit <= 4 { e + 8 } else { u32_at(e + 8)? as usize };
            return Some((cnt, pos));
        }
        None
    };
    let ascii = |ifd: usize, tag: u16| -> Option<String> {
        let (cnt, pos) = find(ifd, tag)?;
        let b = t.get(pos..pos + cnt)?;
        let s = String::from_utf8_lossy(b);
        let s = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
        (!s.is_empty()).then(|| s.to_string())
    };
    let ifd0 = u32_at(4)? as usize;
    let (_, p) = find(ifd0, 0x8769)?;
    let exif = u32_at(p)? as usize;
    let (dt, sub) = match ascii(exif, 0x9003) {
        Some(dt) => (dt, ascii(exif, 0x9291)),
        None => (ascii(exif, 0x9004)?, ascii(exif, 0x9292)),
    };
    parse_time(&dt, sub.as_deref())
}

/// "2026:12:16 13:55:05" ＋ 小數秒 "971" → 秒數
fn parse_time(dt: &str, sub: Option<&str>) -> Option<f64> {
    let (date, time) = dt.trim().split_once(' ')?;
    let d: Vec<i64> = date.split(':').map(|s| s.trim().parse().ok()).collect::<Option<_>>()?;
    let h: Vec<i64> = time.split(':').map(|s| s.trim().parse().ok()).collect::<Option<_>>()?;
    if d.len() != 3 || h.len() != 3 || d[0] < 1900 || !(1..=12).contains(&d[1]) || !(1..=31).contains(&d[2]) {
        return None;
    }
    let mut secs = (days_from_civil(d[0], d[1], d[2]) * 86400 + h[0] * 3600 + h[1] * 60 + h[2]) as f64;
    if let Some(s) = sub {
        let digits: String = s.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = digits.parse::<u64>() {
            secs += v as f64 / 10f64.powi(digits.len() as i32);
        }
    }
    Some(secs)
}

/// 西元日期換成自 1970-01-01 起的天數（Howard Hinnant 的 days_from_civil）
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// 一批照片讀到的拍攝時間
#[derive(Clone, Debug, Default)]
pub struct Times {
    /// 每張照片的拍攝時間（照片順序）
    pub times: Vec<Option<f64>>,
    /// 照片本身沒有、從這個資料夾依檔名讀到的
    pub source: Option<PathBuf>,
    pub from_source: usize,
}

/// 讀一批照片的拍攝時間。照片本身沒有的，依檔名到 `source` 讀；
/// 沒指定時自動在旁邊的資料夾裡找（見 [`guess_source_dir`]）
pub fn read_times(photos: &[PathBuf], source: Option<&Path>) -> Times {
    let mut times: Vec<Option<f64>> = photos.iter().map(|p| capture_time(p)).collect();
    let mut out = Times::default();
    if times.iter().any(|t| t.is_none()) {
        let dir = match source {
            Some(d) => Some(d.to_path_buf()),
            None => guess_source_dir(photos, &times),
        };
        if let Some(dir) = dir {
            let index = stem_index(&dir);
            for (i, p) in photos.iter().enumerate() {
                if times[i].is_some() {
                    continue;
                }
                if let Some(t) = lookup(&index, p) {
                    times[i] = Some(t);
                    out.from_source += 1;
                }
            }
            out.source = Some(dir);
        }
    }
    out.times = times;
    out
}

/// 資料夾裡的檔案依「小寫主檔名」分組（同名不同副檔名的 JPG 與 RAW 都收）
fn stem_index(dir: &Path) -> HashMap<String, Vec<PathBuf>> {
    let mut m: HashMap<String, Vec<PathBuf>> = HashMap::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if !p.is_file() {
                continue;
            }
            if let Some(s) = p.file_stem() {
                m.entry(s.to_string_lossy().to_lowercase()).or_default().push(p);
            }
        }
    }
    m
}

/// 依照片的主檔名在索引裡找一個讀得到拍攝時間的檔案
fn lookup(index: &HashMap<String, Vec<PathBuf>>, photo: &Path) -> Option<f64> {
    let stem = photo.file_stem()?.to_string_lossy().to_lowercase();
    index.get(&stem)?.iter().find_map(|p| capture_time(p))
}

/// 自動找原始檔資料夾：在照片資料夾的兄弟資料夾與子資料夾裡，找一個有
/// 「同檔名、而且讀得到拍攝時間」的（例如 F:\連拍_a93 的原始檔在 F:\a93_連拍_source）。
/// 只拿第一張沒有時間的照片來試，找到就用那個資料夾
pub fn guess_source_dir(photos: &[PathBuf], times: &[Option<f64>]) -> Option<PathBuf> {
    let probe = photos.iter().zip(times).find(|(_, t)| t.is_none())?.0;
    let here = probe.parent()?;
    let stem = probe.file_stem()?.to_string_lossy().to_lowercase();
    let mut cands: Vec<PathBuf> = Vec::new();
    for base in [Some(here), here.parent()].into_iter().flatten() {
        if let Ok(rd) = std::fs::read_dir(base) {
            cands.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir() && p != here).take(300));
        }
    }
    cands.into_iter().find(|d| {
        let Ok(rd) = std::fs::read_dir(d) else { return false };
        rd.flatten().take(20_000).any(|e| {
            let p = e.path();
            p.file_stem().is_some_and(|s| s.to_string_lossy().to_lowercase() == stem)
                && capture_time(&p).is_some()
        })
    })
}

/// 每張照片到下一張的實際間隔（秒）。沒有拍攝時間的照片是 None。
///
/// 先依前後幾張的中位數把連拍切成同速的幾段，每段用整段的平均間隔：
/// 拍攝時間的毫秒是量化過的，逐張照抄會讓同一段裡的張數跳來跳去，
/// 平均才是真正的速度（中位數會落在 8 毫秒＝125 張/秒，平均才是 8.33）。
/// 跟段裡的速度差很多的那一下（例如降速時 73 毫秒的空檔）是真的停頓，保留原值。
/// 最後一張沒有下一張、或跟下一張隔太久（兩串連拍之間），用那一段的平均
pub fn intervals(times: &[Option<f64>]) -> Vec<Option<f64>> {
    let n = times.len();
    let raw: Vec<Option<f64>> = (0..n)
        .map(|i| match (times[i], times.get(i + 1).copied().flatten()) {
            (Some(a), Some(b)) if b > a && b - a < MAX_GAP => Some(b - a),
            _ => None,
        })
        .collect();
    let median = |mut w: Vec<f64>| -> Option<f64> {
        if w.is_empty() {
            return None;
        }
        w.sort_by(|a, b| a.total_cmp(b));
        Some(w[w.len() / 2])
    };
    let local: Vec<Option<f64>> = (0..n)
        .map(|i| {
            times[i]?;
            median((i.saturating_sub(LOCAL)..(i + LOCAL + 1).min(n)).filter_map(|j| raw[j]).collect())
        })
        .collect();
    let mut out = vec![None; n];
    let mut i = 0;
    while i < n {
        let Some(anchor) = local[i] else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < n && local[j].is_some_and(|v| (v - anchor).abs() <= SAME_RATE * anchor) {
            j += 1;
        }
        let med = median(raw[i..j].iter().flatten().copied().collect()).unwrap_or(anchor);
        let tol = (0.5 * med).max(JITTER);
        let inliers: Vec<f64> = raw[i..j].iter().flatten().copied().filter(|d| (d - med).abs() <= tol).collect();
        let mean = if inliers.is_empty() { med } else { inliers.iter().sum::<f64>() / inliers.len() as f64 };
        for k in i..j {
            out[k] = Some(match raw[k] {
                Some(d) if (d - med).abs() > tol => d,
                _ => mean,
            });
        }
        i = j;
    }
    out
}

/// 間隔 `dt` 秒的照片放慢 `slow` 倍要用的每秒張數（1～60）
pub fn fps_for(dt: f64, slow: f32) -> u32 {
    (1.0 / (dt * slow.max(0.01) as f64)).round().clamp(1.0, 60.0) as u32
}

/// 每張照片的每秒張數；沒有拍攝時間的是 None（維持原本的設定）
pub fn plan(iv: &[Option<f64>], slow: f32) -> Vec<Option<u32>> {
    iv.iter().map(|d| d.map(|d| fps_for(d, slow))).collect()
}

/// 預設的放慢倍數：讓拍得最密的那段用 `fps` 播。
/// 只看至少出現三次的間隔（一段的平均），降速時零星的一兩張不算
pub fn default_slow(iv: &[Option<f64>], fps: u32) -> f32 {
    let mut count: HashMap<u64, usize> = HashMap::new();
    for d in iv.iter().flatten() {
        *count.entry(d.to_bits()).or_default() += 1;
    }
    let pick = |need: usize| {
        count
            .iter()
            .filter(|(_, &c)| c >= need)
            .map(|(&b, _)| f64::from_bits(b))
            .fold(f64::INFINITY, f64::min)
    };
    let min = Some(pick(3)).filter(|m| m.is_finite()).unwrap_or_else(|| pick(1));
    if !min.is_finite() || min <= 0.0 {
        return 1.0;
    }
    let s = (1.0 / min / fps.max(1) as f64) as f32;
    // 取到 0.5 倍，看起來才是個整齊的數字
    ((s * 2.0).round() / 2.0).clamp(SLOW_MIN, SLOW_MAX)
}

/// 使用者在套用前自己改的段：(第一張, 最後一張)（1 起算）→ 每秒張數
pub type Edits = HashMap<(usize, usize), u32>;

/// 把自己改的張數蓋到自動算的上面
pub fn apply_edits(plan: &mut [Option<u32>], edits: &Edits) {
    for (&(a, b), &f) in edits {
        for p in plan.iter_mut().take(b).skip(a - 1) {
            *p = Some(f.clamp(1, 60));
        }
    }
}

/// 給人看的分段：(第一張, 最後一張, 實際每秒幾張, 套用後的每秒張數)，1 起算。
/// 套用後張數一樣的連續照片併成一段；沒有拍攝時間的那幾段實際張數是 None
pub fn segments(iv: &[Option<f64>], plan: &[Option<u32>]) -> Vec<(usize, usize, Option<f64>, Option<u32>)> {
    let mut v: Vec<(usize, usize, Option<f64>, Option<u32>)> = Vec::new();
    let mut sum = 0.0f64;
    for (i, (&d, &f)) in iv.iter().zip(plan).enumerate() {
        match v.last_mut() {
            Some(last) if last.3 == f && last.1 == i => last.1 = i + 1,
            _ => {
                sum = 0.0;
                v.push((i + 1, i + 1, None, f));
            }
        }
        if let Some(d) = d {
            sum += d;
            let last = v.last_mut().unwrap();
            last.2 = Some((last.1 - last.0 + 1) as f64 / sum);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 套用前改其中一段：只有那一段變，頭尾兩張都算在內
    #[test]
    fn edits_replace_only_their_segment() {
        let iv: Vec<Option<f64>> = [vec![Some(1.0 / 120.0); 4], vec![Some(0.05); 3], vec![None]].concat();
        let mut p = plan(&iv, 12.0);
        let segs = segments(&iv, &p);
        assert_eq!((segs[1].0, segs[1].1, segs[1].3), (5, 7, Some(2)));
        apply_edits(&mut p, &Edits::from([((5, 7), 3)]));
        assert_eq!(p, [vec![Some(10); 4], vec![Some(3); 3], vec![None]].concat());
    }

    /// 一個最小的 TIFF：IFD0 只有指向 EXIF IFD 的欄位，EXIF IFD 有原始拍攝時間與小數秒
    fn tiff(le: bool, dt: &str, sub: &str) -> Vec<u8> {
        let w16 = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let w32 = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let mut b: Vec<u8> = Vec::new();
        b.extend_from_slice(if le { b"II" } else { b"MM" });
        b.extend_from_slice(&w16(42));
        b.extend_from_slice(&w32(8));
        // IFD0（位置 8）：一個欄位 0x8769 → EXIF IFD 在 26
        b.extend_from_slice(&w16(1));
        b.extend_from_slice(&w16(0x8769));
        b.extend_from_slice(&w16(4));
        b.extend_from_slice(&w32(1));
        b.extend_from_slice(&w32(26));
        b.extend_from_slice(&w32(0));
        // EXIF IFD（位置 26）：0x9003 指到後面的字串、0x9291 小數秒（4 個字元內直接放在欄位裡）
        let dt_at = 26 + 2 + 2 * 12 + 4;
        b.extend_from_slice(&w16(2));
        b.extend_from_slice(&w16(0x9003));
        b.extend_from_slice(&w16(2));
        b.extend_from_slice(&w32(dt.len() as u32 + 1));
        b.extend_from_slice(&w32(dt_at as u32));
        b.extend_from_slice(&w16(0x9291));
        b.extend_from_slice(&w16(2));
        b.extend_from_slice(&w32(sub.len() as u32 + 1));
        let mut inline = [0u8; 4];
        inline[..sub.len()].copy_from_slice(sub.as_bytes());
        b.extend_from_slice(&inline);
        b.extend_from_slice(&w32(0));
        assert_eq!(b.len(), dt_at);
        b.extend_from_slice(dt.as_bytes());
        b.push(0);
        b
    }

    #[test]
    fn reads_original_time_with_subseconds_both_byte_orders() {
        for le in [true, false] {
            let a = tiff_capture_time(&tiff(le, "2026:12:16 13:55:05", "971")).unwrap();
            let b = tiff_capture_time(&tiff(le, "2026:12:16 13:55:06", "021")).unwrap();
            assert!((b - a - 0.05).abs() < 1e-6, "{}", b - a);
        }
        // 跨日、跨年也是連續的
        let a = tiff_capture_time(&tiff(true, "2026:12:31 23:59:59", "9")).unwrap();
        let b = tiff_capture_time(&tiff(true, "2027:01:01 00:00:00", "1")).unwrap();
        assert!((b - a - 0.2).abs() < 1e-6);
        assert!(tiff_capture_time(&tiff(true, "0000:00:00 00:00:00", "")).is_none());
    }

    #[test]
    fn jpeg_with_exif_segment() {
        let t = tiff(true, "2026:12:16 13:55:05", "5");
        let mut j = vec![0xFF, 0xD8, 0xFF, 0xE1];
        j.extend_from_slice(&((t.len() + 8) as u16).to_be_bytes());
        j.extend_from_slice(b"Exif\0\0");
        j.extend_from_slice(&t);
        j.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9]);
        let p = std::env::temp_dir().join(format!("p2v_shot_{}.jpg", std::process::id()));
        std::fs::write(&p, &j).unwrap();
        let got = capture_time(&p);
        let _ = std::fs::remove_file(&p);
        let want = parse_time("2026:12:16 13:55:05", Some("5")).unwrap();
        assert_eq!(got, Some(want));
    }

    /// a93 實際的間隔（毫秒）：120 張/秒記成 3、14、8 交錯，降速時 73、10、74、66，之後每張 50
    fn a93_like() -> Vec<Option<f64>> {
        let mut gaps: Vec<f64> = Vec::new();
        for k in 0..40 {
            gaps.push([8.0, 3.0, 14.0, 8.0, 9.0][k % 5]);
        }
        gaps.extend([73.0, 10.0, 74.0, 66.0]);
        gaps.extend(std::iter::repeat_n(50.0, 20));
        let mut t = 100.0;
        let mut v = vec![Some(t)];
        for g in gaps {
            t += g / 1000.0;
            v.push(Some(t));
        }
        v
    }

    #[test]
    fn jittery_120fps_and_20fps_get_steady_rates() {
        let iv = intervals(&a93_like());
        let slow = default_slow(&iv, 24);
        assert_eq!(slow, 5.0);
        let p = plan(&iv, slow);
        // 120 張/秒那段全部 24 fps（不被 3、14 毫秒的量化帶著跳）
        assert!(p[..38].iter().all(|&f| f == Some(24)), "{p:?}");
        // 20 張/秒那段 4 fps，最後一張沿用
        assert!(p[48..].iter().all(|&f| f == Some(4)), "{p:?}");
        let segs = segments(&iv, &p);
        assert_eq!((segs[0].0, segs[0].3), (1, Some(24)));
        assert!((segs[0].2.unwrap() - 120.0).abs() < 8.0, "{segs:?}");
        let last = segs.last().unwrap();
        assert_eq!((last.1, last.3), (65, Some(4)));
        assert!((last.2.unwrap() - 20.0).abs() < 1.0, "{segs:?}");
    }

    #[test]
    fn missing_times_and_long_breaks() {
        let mut t: Vec<Option<f64>> = (0..10).map(|i| Some(i as f64 * 0.05)).collect();
        t[4] = None;
        // 兩串連拍之間停了 30 秒：那一張看前後的間隔，不會停半分鐘
        for v in t.iter_mut().skip(7).flatten() {
            *v += 30.0;
        }
        let iv = intervals(&t);
        assert_eq!(iv[4], None);
        assert!(iv.iter().flatten().all(|&d| (d - 0.05).abs() < 1e-9), "{iv:?}");
        let p = plan(&iv, 1.0);
        assert_eq!(p[4], None);
        assert_eq!(p[6], Some(20));
        assert!(intervals(&[None, None]).iter().all(|d| d.is_none()));
        assert_eq!(fps_for(10.0, 1.0), 1);
        assert_eq!(fps_for(0.001, 1.0), 60);
    }
}
