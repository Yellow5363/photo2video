//! 硬碟管理 ▸ 資料備份：比對來源與目的兩個資料夾。
//!
//! 規則就三條，和使用者在畫面上讀到的一模一樣：
//!
//! 1. 同名的檔案，**來源比較新就覆蓋掉目的那一份**。
//! 2. 目的沒有的檔案直接拷過去。
//! 3. 目的地多餘的檔案（來源沒有的），勾了「保留」就不動，沒勾就刪掉——
//!    丟資源回收筒，剛刪的那批可以一鍵放回原位（見 [`restore`]）。
//!
//! 寫進去的位置是**目的資料夾底下、與來源同名的那一個**（見 [`target`]），
//! 不存在就建起來。
//!
//! 隱藏／系統檔與 macOS 的雜檔一律當作不存在（見 [`is_junk`]）：使用者在
//! 檔案總管看不到的東西，出現在待辦清單上只會讓人以為程式壞了。
//!
//! **只往目的資料夾寫**：目的那份比較新時就原封不動留著，不會反過來動到
//! 來源。來源資料夾在整個過程中都是唯讀的。
//!
//! 「目的比較新就留著」是預設，可以由使用者關掉（`keep_newer`，見 [`plan`]）：
//! 目的那邊被別的程式改過、要拿來源蓋回去時用得上。關掉之前畫面上會先警告
//! 一次——覆蓋不像刪除會進資源回收筒，蓋掉就真的沒了。
//!
//! 這裡只負責「算出要做哪些事」與「做一件事」；進度、取消與畫面在 main.rs，
//! 與其他模組同一套作法。

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

/// 兩邊的修改時間差多少以內算「同一份」。
///
/// FAT32／exFAT 的時間戳只有 2 秒解析度，同一個檔案拷到隨身碟再拷回來就會
/// 差個 1 秒。不放寬的話每次備份都會把整批檔案再抄一次，備份永遠跑不完
const MTIME_SLACK: Duration = Duration::from_secs(2);

/// 使用者按了中止時掃描回報的訊息（main.rs 靠它分辨「中止」與「出錯」）
pub const CANCELLED: &str = "已中止";

/// 一個檔案要做的事
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// 目的沒有這個檔：從來源拷過去
    Copy,
    /// 兩邊都有、來源比較新：覆蓋掉目的那一份
    Update,
    /// 兩邊都有、**目的那份比較新**：只有取消「不覆蓋目的比較新的檔案」
    /// 才會出現，用來源把它蓋回去。
    ///
    /// 和 [`Kind::Update`] 做的事一樣（拷過去蓋掉），但清單上要分得出來：
    /// 這是整個備份裡唯一會讓「比較新的內容」消失的一種，而且救不回來
    /// （覆蓋不像刪除會進資源回收筒）
    Overwrite,
    /// 只有目的有：勾了「保留」就不動，沒勾就刪掉
    Extra,
}

impl Kind {
    /// 清單上那一欄的字
    pub fn label(self) -> &'static str {
        match self {
            Kind::Copy => "新增",
            Kind::Update => "更新",
            Kind::Overwrite => "覆蓋較新",
            Kind::Extra => "目的地多餘檔案",
        }
    }

    /// 清單的排序順序。HashMap 出來的順序是亂的，不固定下來的話
    /// 同一組資料夾比對兩次，清單的排法會不一樣
    fn order(self) -> u8 {
        match self {
            Kind::Copy => 0,
            Kind::Update => 1,
            Kind::Overwrite => 2,
            Kind::Extra => 3,
        }
    }
}

/// 要對某一個檔案做的一件事
#[derive(Clone)]
pub struct Action {
    /// 相對於資料夾根的路徑（來源與目的共用這一段）
    pub rel: PathBuf,
    pub kind: Kind,
    /// 這件事要搬（或要刪）多少位元組，顯示總量用
    pub bytes: u64,
}

/// 兩邊都有、目的那份比較新，因此原封不動留著的一個檔案
#[derive(Clone)]
pub struct NewerDst {
    /// 相對於資料夾根的路徑
    pub rel: PathBuf,
    /// 目的那一份的大小（清單上寫的是目的的路徑，大小也跟著寫那一份）
    pub bytes: u64,
}

/// 比對的結果：要動的都在 `actions` 裡，一樣的只留一個數字。
///
/// 不把「兩邊一樣」的那幾萬個檔案也收進清單：使用者不會去看，
/// 但十萬筆 PathBuf 是實打實的幾十 MB
#[derive(Default)]
pub struct Plan {
    pub actions: Vec<Action>,
    /// 兩邊一模一樣、不必動的檔案數
    pub same: usize,
    /// 目的那份比較新、因此原封不動留著的檔案，照路徑排好。
    ///
    /// 只往目的寫，所以這幾個不是「要做的事」，不能放進 `actions`（件數、
    /// 進度、確認框都照它算）——但也不是「相同」，而且是**沒備份到**的，
    /// 使用者要看得到是哪幾個。
    ///
    /// 取消「不覆蓋目的比較新的檔案」時這裡會是空的，那幾個檔案改成排進
    /// [`Kind::Overwrite`]
    pub newer_dst: Vec<NewerDst>,
    /// 掃描時讀不到、只好跳過的資料夾（權限不足、被別的程式鎖住之類）
    pub skipped: Vec<String>,
    /// 當作不存在的隱藏／系統檔與 macOS 雜檔（兩邊加總，見 [`is_junk`]），
    /// 完整路徑。給畫面上交代用：檔案總管看到 3 個、程式說相同 3 個，
    /// 中間少掉的那幾個去哪了要說得出來，使用者想看也列得出來
    pub ignored: Vec<PathBuf>,
}

impl Plan {
    /// 某一種事有幾件
    pub fn count(&self, kind: Kind) -> usize {
        self.actions.iter().filter(|a| a.kind == kind).count()
    }

    /// 某一種事總共多少位元組
    pub fn bytes(&self, kind: Kind) -> u64 {
        self.actions
            .iter()
            .filter(|a| a.kind == kind)
            .map(|a| a.bytes)
            .sum()
    }

    /// 這份比對結果裡，真的會動到檔案的件數。
    ///
    /// 勾了「保留目的資料夾多餘的檔案」時，那幾件只是列出來給人看的，
    /// 一個檔案都不會動——所以不能算進來（算了的話，「目的地多餘檔案 82、
    /// 相同 82」這種一件事都不用做的狀況，按鈕還會是亮的）
    pub fn todo(&self, keep_extra: bool) -> usize {
        if keep_extra {
            self.actions.len() - self.count(Kind::Extra)
        } else {
            self.actions.len()
        }
    }
}

/// 檔案大小的人話。備份動輒好幾萬個檔案，位元組數字看不出多少
pub fn fmt_size(bytes: u64) -> String {
    const K: f64 = 1024.0;
    let b = bytes as f64;
    if b < K {
        format!("{bytes} B")
    } else if b < K * K {
        format!("{:.0} KB", b / K)
    } else if b < K * K * K {
        format!("{:.1} MB", b / (K * K))
    } else {
        format!("{:.2} GB", b / (K * K * K))
    }
}

/// 實際要寫進去的資料夾。
///
/// 「備份 `F:\2025_鳥_精選` 到 `O:\`」講的是 `O:\2025_鳥_精選`，不是把照片
/// 倒在 `O:\` 的根目錄——同一顆備份碟才放得下好幾組資料夾。所以挑的目的
/// 資料夾底下會再套一層與來源同名的資料夾（不存在就建起來）。
///
/// **但挑的那個自己就叫這個名字時就用它**：使用者已經直接挑到
/// `O:\2025_鳥_精選` 了，再套一層會變成 `O:\2025_鳥_精選\2025_鳥_精選`。
///
/// 來源是磁碟機根目錄（沒有名字）時也直接寫進去
pub fn target(src: &Path, dst: &Path) -> PathBuf {
    let Some(name) = src.file_name() else {
        return dst.to_path_buf();
    };
    if dst.file_name().is_some_and(|d| same_name(d, name)) {
        return dst.to_path_buf();
    }
    dst.join(name)
}

/// 兩個資料夾名稱算不算同一個（Windows 的檔名不分大小寫）
fn same_name(a: &std::ffi::OsStr, b: &std::ffi::OsStr) -> bool {
    if cfg!(windows) {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    } else {
        a == b
    }
}

/// 這兩個資料夾能不能拿來備份（`dst` 傳的是 [`target`] 算出來的那一個）。
///
/// 一個在另一個裡面一定要擋：目的在來源底下時，剛拷進去的東西下一輪又被
/// 當成來源的一部分，會一層一層拷到磁碟滿為止
pub fn validate(src: &Path, dst: &Path) -> Result<(), String> {
    if !src.is_dir() {
        return Err("來源資料夾不存在（可能已被刪除、改名，或在拔掉的隨身碟上）".into());
    }
    // 目的還不存在沒關係——第一次備份就會把它建出來。但它的上一層一定要在，
    // 不然就是隨身碟被拔掉或那個位置已經被刪掉了
    if !dst.is_dir() {
        let parent_ok = dst.parent().is_some_and(|p| p.is_dir());
        if !parent_ok || dst.exists() {
            return Err("目的資料夾不存在（可能已被刪除、改名，或在拔掉的隨身碟上）".into());
        }
    }
    let s = norm(src);
    let d = norm(dst);
    if s == d {
        return Err("來源與目的是同一個資料夾".into());
    }
    if d.starts_with(&s) {
        return Err("目的資料夾在來源資料夾裡面，會一層一層拷貝下去".into());
    }
    if s.starts_with(&d) {
        return Err("來源資料夾在目的資料夾裡面，會一層一層拷貝下去".into());
    }
    Ok(())
}

/// 兩個路徑指的是不是同一個資料夾（跟隨捷徑，Windows 不分大小寫；
/// 路徑還不存在也比得出來，見 [`norm`]）。
///
/// 畫面上放好幾組來源→目的時用它擋「兩組寫到同一個地方」：沒勾「保留」
/// 的話，後面那組會把前面那組剛拷進去的檔案當成多餘的刪掉
pub fn same_dir(a: &Path, b: &Path) -> bool {
    norm(a) == norm(b)
}

/// 比對路徑用的正規化形式：解到真實路徑（跟隨替身與捷徑），Windows 再壓成
/// 小寫（檔名不分大小寫）。
///
/// 路徑可能**還不存在**（目的資料夾等著被建起來），這時往上找到第一個解得開
/// 的祖先再把剩下的段接回去——直接拿原樣的路徑比會變成「一邊是
/// `\\?\F:\照片`、一邊是 `O:\照片`」，包含關係就檢查不出來了
fn norm(p: &Path) -> PathBuf {
    let lower = |path: PathBuf| {
        if cfg!(windows) {
            PathBuf::from(path.to_string_lossy().to_lowercase())
        } else {
            path
        }
    };
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = p.to_path_buf();
    loop {
        if let Ok(c) = fs::canonicalize(&cur) {
            let mut out = c;
            for seg in rest.iter().rev() {
                out.push(seg);
            }
            return lower(out);
        }
        let Some(name) = cur.file_name().map(|n| n.to_os_string()) else {
            return lower(p.to_path_buf());
        };
        rest.push(name);
        if !cur.pop() {
            return lower(p.to_path_buf());
        }
    }
}

/// 這個檔案／資料夾要不要**當作不存在**。
///
/// 判斷的標準是「使用者在檔案總管看不看得到」：看不到的東西出現在待辦清單
/// 上，只會讓人以為程式壞了（`spring` 裡明明只有 3 張照片，卻說有 6 個檔案
/// 要處理）。備份的是照片，這些雜檔本來就不必跟著搬。
///
/// 認的是**名字**，不是隱藏屬性。
///
/// 一度改成「帶隱藏屬性就當作不存在」，但隱藏不等於不重要：Lightroom 目錄庫
/// 資料夾裡的 `PackageIcon.ico` 是隱藏的，卻是那個資料夾的一部分，備份漏掉
/// 就不是完整的備份。名單列出來才管得住範圍。
///
/// - macOS 拷到外接碟時，每個檔案旁邊留的 `._原檔名` 附屬檔（AppleDouble，
///   存 Finder 標籤與資源分支），以及 `.DS_Store` 那一票索引／快取資料夾。
/// - `Thumbs.db` 是 Windows 的縮圖快取，刪了會自己重建。
/// - `$RECYCLE.BIN` 與 `System Volume Information`：目的挑到磁碟機根目錄時，
///   不能把整個回收筒與系統還原點算成「目的地多餘檔案」。
///
/// `desktop.ini` **要**跟著備份：它是資料夾自訂圖示的另一半（另一半是資料夾
/// 的系統屬性，見 [`copy_dir_attrs`]），少了它 Lightroom 目錄庫備份出來的
/// 圖示就不對
fn is_junk(entry: &fs::DirEntry) -> bool {
    /// 名字對上就當作不存在（不分大小寫）
    const JUNK: [&str; 8] = [
        ".DS_Store",
        ".fseventsd",
        ".Spotlight-V100",
        ".TemporaryItems",
        ".Trashes",
        "Thumbs.db",
        "$RECYCLE.BIN",
        "System Volume Information",
    ];
    let name = entry.file_name();
    let name = name.to_string_lossy();
    name.starts_with("._") || JUNK.iter().any(|j| name.eq_ignore_ascii_case(j))
}

/// 把來源資料夾的隱藏／系統屬性帶到目的那一份。
///
/// Windows 要顯示資料夾的自訂圖示，靠的是「資料夾帶系統屬性 ＋ 裡面有
/// `desktop.ini`」兩者俱全——Lightroom 的 `xxx.lrcat-data` 正是這樣。新建的
/// 目的資料夾預設是一般屬性，不補這一下，備份出來的圖示就不對。
///
/// **每次都檢查、不是只在新建時補**：資料夾可能是上一版程式建的（那時還
/// 沒補屬性），只在新建時處理的話那些永遠不會被修好。
///
/// 檔案不必自己處理：Windows 的 `CopyFileW`（`fs::copy` 底下就是它）本來就會
/// 把屬性一起帶過去。設不起來也不算錯誤，內容才是重點
#[cfg(windows)]
fn copy_dir_attrs(from: &Path, to: &Path) {
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::fs::MetadataExt;
    extern "system" {
        fn SetFileAttributesW(path: *const u16, attrs: u32) -> i32;
    }
    // FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM。唯讀不帶：資料夾的唯讀
    // 在 Windows 上另有含義（也是「我有自訂設定」的旗標之一），但它會讓
    // 某些程式誤判成不能寫，帶了風險大於好處
    const KEEP: u32 = 0x2 | 0x4;
    let (Ok(src_md), Ok(dst_md)) = (fs::metadata(from), fs::metadata(to)) else {
        return;
    };
    let want = src_md.file_attributes() & KEEP;
    // 已經一樣就不必寫（每個檔案都會走過它的每一層，能省就省）
    if want == dst_md.file_attributes() & KEEP {
        return;
    }
    // 保留目的原本那些與顯示無關的旗標（封存、壓縮…），只換這兩個
    let attrs = (dst_md.file_attributes() & !KEEP) | want;
    let mut wide: Vec<u16> = to.as_os_str().encode_wide().collect();
    wide.push(0);
    // SetFileAttributesW 會換掉整組屬性，但改不動 DIRECTORY 那種由系統維護的
    unsafe { SetFileAttributesW(wide.as_ptr(), attrs) };
}

#[cfg(not(windows))]
fn copy_dir_attrs(_from: &Path, _to: &Path) {}

/// 掃到的一個檔案
struct Found {
    /// 相對於資料夾根的路徑（原樣，寫檔時要用）
    rel: PathBuf,
    len: u64,
    mtime: SystemTime,
}

/// 兩邊配對用的鍵。
///
/// Windows 的檔名不分大小寫，同一個檔案只是大小寫寫法不同，不該被當成
/// 「來源多一個、目的多一個」——那會多拷一次，沒勾保留時還會把另一份刪掉
fn key_of(rel: &Path) -> String {
    let s = rel.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

/// 掃出一個資料夾底下的所有檔案。
///
/// 回傳（配對鍵 → 檔案, 讀不到而跳過的資料夾）。根資料夾讀不到就直接失敗——
/// 那是選錯地方或沒有權限，繼續跑只會得到一份「什麼都沒有」的假結果，
/// 而「來源什麼都沒有」在沒勾保留時等於把目的整個清空
fn scan(
    root: &Path,
    recursive: bool,
    cancel: &AtomicBool,
) -> Result<(HashMap<String, Found>, Vec<String>, Vec<PathBuf>), String> {
    let mut out: HashMap<String, Found> = HashMap::new();
    let mut skipped: Vec<String> = Vec::new();
    let mut ignored: Vec<PathBuf> = Vec::new();
    // 待掃的子資料夾（相對路徑；空的那個＝根本身）
    let mut dirs: Vec<PathBuf> = vec![PathBuf::new()];
    let mut is_root = true;
    while let Some(rel_dir) = dirs.pop() {
        if cancel.load(Ordering::Relaxed) {
            return Err(CANCELLED.into());
        }
        let dir = root.join(&rel_dir);
        let rd = match fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(e) => {
                if is_root {
                    return Err(format!("無法讀取「{}」：{e}", dir.display()));
                }
                skipped.push(format!("{}（{e}）", dir.display()));
                continue;
            }
        };
        is_root = false;
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            // 捷徑（符號連結／junction）不跟進去：它可能指回自己形成無窮迴圈，
            // 連結後面那份資料也不屬於這個資料夾，不該被備份走
            if ft.is_symlink() {
                continue;
            }
            // 檔案總管看不到的就當作不存在（macOS 的 ._ 附屬檔、回收筒…）
            if is_junk(&e) {
                if ft.is_file() {
                    ignored.push(e.path());
                }
                continue;
            }
            let rel = rel_dir.join(e.file_name());
            if ft.is_dir() {
                if recursive {
                    dirs.push(rel);
                }
            } else if ft.is_file() {
                let Ok(md) = e.metadata() else { continue };
                out.insert(
                    key_of(&rel),
                    Found {
                        rel,
                        len: md.len(),
                        mtime: md.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                    },
                );
            }
        }
    }
    Ok((out, skipped, ignored))
}

/// `a` 是不是比 `b` 新。差在 [`MTIME_SLACK`] 以內回 `None`（當成一樣新）
fn newer(a: SystemTime, b: SystemTime) -> Option<bool> {
    match a.duration_since(b) {
        Ok(d) if d > MTIME_SLACK => Some(true),
        Ok(_) => None,
        Err(e) if e.duration() > MTIME_SLACK => Some(false),
        Err(_) => None,
    }
}

/// 比對兩個資料夾，算出要做哪些事（這一步不動到任何檔案）。
///
/// `keep_newer`＝目的那份比較新時原封不動留著（正常情況）。取消它就把那幾個
/// 也排成 [`Kind::Overwrite`]，用來源蓋回去——來源才是「對的那一份」、目的
/// 被別的程式動過時要的就是這個
pub fn plan(
    src: &Path,
    dst: &Path,
    recursive: bool,
    keep_newer: bool,
    cancel: &AtomicBool,
) -> Result<Plan, String> {
    validate(src, dst)?;
    let (a, mut skipped, mut ignored) = scan(src, recursive, cancel)?;
    // 目的資料夾還沒建起來：當成空的，整批都是「新增」
    let (b, skipped_dst, ignored_dst) = if dst.is_dir() {
        scan(dst, recursive, cancel)?
    } else {
        (HashMap::new(), Vec::new(), Vec::new())
    };
    skipped.extend(skipped_dst);
    ignored.extend(ignored_dst);

    let mut actions: Vec<Action> = Vec::new();
    let mut same = 0usize;
    let mut newer_dst: Vec<NewerDst> = Vec::new();
    for (k, s) in &a {
        match b.get(k) {
            // 目的沒有：直接拷過去
            None => actions.push(Action {
                rel: s.rel.clone(),
                kind: Kind::Copy,
                bytes: s.len,
            }),
            Some(d) => match newer(s.mtime, d.mtime) {
                Some(true) => actions.push(Action {
                    rel: s.rel.clone(),
                    kind: Kind::Update,
                    bytes: s.len,
                }),
                // 目的那份比較新：只往目的寫，所以原封不動留著。
                // 除非使用者自己取消了「不覆蓋目的比較新的檔案」
                Some(false) if keep_newer => newer_dst.push(NewerDst {
                    rel: d.rel.clone(),
                    bytes: d.len,
                }),
                Some(false) => actions.push(Action {
                    rel: s.rel.clone(),
                    kind: Kind::Overwrite,
                    bytes: s.len,
                }),
                // 一樣新、也一樣大：同一份，不必動
                None if s.len == d.len => same += 1,
                // 一樣新卻不一樣大：其中一份是上次拷到一半留下的。
                // 時間分不出勝負，備份就以來源那份為準補一次
                None => actions.push(Action {
                    rel: s.rel.clone(),
                    kind: Kind::Update,
                    bytes: s.len,
                }),
            },
        }
    }
    for (k, d) in &b {
        if !a.contains_key(k) {
            actions.push(Action {
                rel: d.rel.clone(),
                kind: Kind::Extra,
                bytes: d.len,
            });
        }
    }
    actions.sort_by(|x, y| {
        x.kind
            .order()
            .cmp(&y.kind.order())
            .then_with(|| x.rel.cmp(&y.rel))
    });
    newer_dst.sort_by(|x, y| x.rel.cmp(&y.rel));
    Ok(Plan {
        actions,
        same,
        newer_dst,
        skipped,
        ignored,
    })
}

/// 丟進資源回收筒的一個檔案：原本的完整路徑，加上丟之前記下的身分。
///
/// 身分是 `(裝置, inode)`。放進回收筒是同一顆磁碟內的 rename，inode 不變，
/// 放回去之前拿它比對，才分得出回收筒裡那個同名檔案是不是這次丟的那一份
/// （見 macOS 版 [`restore`] 的說明）。Windows 的回收筒自己記得每一筆的
/// 原路徑與刪除時間，不靠它，那邊永遠是 `None`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trashed {
    pub path: PathBuf,
    pub id: Option<(u64, u64)>,
}

/// 丟進資源回收筒，丟之前先記下身分（見 [`Trashed`]）。用 `symlink_metadata`：
/// 丟的是連結本身時記的也得是連結本身。讀不到就記 `None`，macOS 的放回
/// 會因此拒絕照名字亂猜，寧可請使用者自己到垃圾桶放回
fn trash_file(p: &Path) -> Result<Trashed, trash::Error> {
    #[cfg(unix)]
    let id = {
        use std::os::unix::fs::MetadataExt;
        fs::symlink_metadata(p).ok().map(|m| (m.dev(), m.ino()))
    };
    #[cfg(not(unix))]
    let id = None;
    trash_delete(p)?;
    Ok(Trashed {
        path: p.to_path_buf(),
        id,
    })
}

#[cfg(not(target_os = "macos"))]
fn trash_delete(p: &Path) -> Result<(), trash::Error> {
    trash::delete(p)
}

/// macOS 不請 Finder 丟（`trash` 套件的預設），改叫系統的 `trashItemAtURL`。
///
/// 請 Finder 丟的話**每丟一個檔案就響一次**垃圾桶的音效——清掉幾千個多餘
/// 檔案時喇叭會連響好幾分鐘；每個檔案還要另外跑一次 osascript，慢很多。
/// Finder 丟走東西後還會在那個資料夾裡寫一個新的 .DS_Store，雜檔明明都丟光
/// 了，資料夾卻因為多了它而收不掉（見 [`prune_empty_dirs`]）。
///
/// 代價是 Finder 垃圾桶的右鍵選單在某些系統上不會有「放回原處」。本程式的
/// 「↩ 還原剛才刪除的…」不靠它（見 macOS 版 [`restore`]：照檔名與 inode 到
/// 垃圾桶資料夾找），檔案一樣是原名搬進同一個垃圾桶，手動拖出來也行
#[cfg(target_os = "macos")]
fn trash_delete(p: &Path) -> Result<(), trash::Error> {
    use trash::macos::{DeleteMethod, TrashContextExtMacos};
    let mut ctx = trash::TrashContext::new();
    ctx.set_delete_method(DeleteMethod::NsFileManager);
    ctx.delete(p)
}

/// 做掉一件事。錯誤訊息裡帶相對路徑，整批跑完才一起顯示。
///
/// 寫的一律是目的那一邊——`src_root` 只拿來讀。
///
/// 回傳真的丟進資源回收筒的那個檔案（只有多餘檔案、而且沒勾保留時才有），
/// 「還原」靠這筆紀錄放回去。
///
/// 程式本身走 [`apply_with_progress`]（要顯示剩餘時間），這個不帶進度的
/// 版本留給測試用
#[cfg(test)]
pub fn apply(
    act: &Action,
    src_root: &Path,
    dst_root: &Path,
    keep_extra: bool,
) -> Result<Option<Trashed>, String> {
    apply_with_progress(act, src_root, dst_root, keep_extra, &mut |_| {})
}

/// 與 [`apply`] 相同，複製的途中會一直回報「這個檔案已經拷了幾個位元組」。
///
/// 一批只有十幾支影片時，只數「做完幾件」的進度會在 0 停好幾分鐘；
/// 照位元組算才估得出剩餘時間（與檔案總管的複製視窗同一個算法）。
/// 回報的數字可能略大於 [`Action::bytes`]（Windows 連附屬的資料流一起算），
/// 呼叫端自己封頂
pub fn apply_with_progress(
    act: &Action,
    src_root: &Path,
    dst_root: &Path,
    keep_extra: bool,
    on_bytes: &mut dyn FnMut(u64),
) -> Result<Option<Trashed>, String> {
    let in_src = src_root.join(&act.rel);
    let in_dst = dst_root.join(&act.rel);
    match act.kind {
        Kind::Copy | Kind::Update | Kind::Overwrite => {
            create_dirs_for(src_root, dst_root, &act.rel)?;
            copy_file(&in_src, &in_dst, &act.rel, on_bytes)?;
            Ok(None)
        }
        Kind::Extra => {
            if keep_extra {
                return Ok(None);
            }
            // 丟資源回收筒，不直接砍：這是整個備份唯一會讓檔案消失的地方，
            // 勾錯開關按下去的人得有路可退（見 [`restore`]）
            trash_file(&in_dst)
                .map(Some)
                .map_err(|e| format!("{}：無法移到資源回收筒（{e}）", act.rel.display()))
        }
    }
}

/// 把剛才刪掉的那批檔案從資源回收筒放回原位。
///
/// 回收筒裡可能有同一個路徑刪了好幾次的舊版本，只拿**最近刪的那一份**；
/// 找不到的（回收筒被清過）與放回去時撞到同名檔案的，各自列進錯誤。
///
/// 回傳（真的放回去的那幾個路徑, 錯誤訊息）。回的是路徑不是數字，
/// 呼叫端才分得出裡面哪幾個是使用者看得見、該報進數字的
#[cfg(any(windows, target_os = "linux"))]
pub fn restore(items: &[Trashed]) -> (Vec<PathBuf>, Vec<String>) {
    use std::collections::HashMap;

    // 回收筒自己記得每一筆的原路徑與刪除時間，這裡只用路徑；身分比對是 macOS 的事
    let paths: Vec<PathBuf> = items.iter().map(|t| t.path.clone()).collect();

    let items = match trash::os_limited::list() {
        Ok(items) => items,
        Err(e) => return (Vec::new(), vec![format!("讀不到資源回收筒（{e}）")]),
    };
    // 要找的路徑 → 回收筒裡最近刪的那一份
    let mut wanted: HashMap<PathBuf, Option<trash::TrashItem>> =
        paths.iter().map(|p| (norm(p), None)).collect();
    for mut item in items {
        // 先把可能被藏掉的副檔名補回來（見 [`trash_item_name`]）：比對要靠它，
        // 放回去時 trash 也是照這個名字命名，不補的話「照片.jpg」會變成「照片」
        item.name = trash_item_name(&item);
        let key = norm(&item.original_path());
        if let Some(slot) = wanted.get_mut(&key) {
            let newer = slot
                .as_ref()
                .is_none_or(|have| item.time_deleted > have.time_deleted);
            if newer {
                *slot = Some(item);
            }
        }
    }
    let mut errs: Vec<String> = Vec::new();
    let mut picked: Vec<trash::TrashItem> = Vec::new();
    for (i, p) in paths.iter().enumerate() {
        match wanted.get_mut(&norm(p)).and_then(|s| s.take()) {
            Some(item) => picked.push(item),
            // 同一個路徑在清單裡出現兩次時第二次會拿不到，那不算找不到
            None if paths[..i].iter().any(|q| norm(q) == norm(p)) => {}
            None => errs.push(format!("{}：資源回收筒裡找不到（可能已經被清空）", p.display())),
        }
    }
    // 刪完檔案時空掉的資料夾也被收掉了，先把它們建回來——Windows 放回去
    // 的動作是「搬到那個資料夾」，資料夾不在就會失敗
    for item in &picked {
        let _ = fs::create_dir_all(&item.original_parent);
    }
    let mut restored: Vec<PathBuf> = Vec::new();
    // 撞到同名檔案時整批會停在那一個；把它挑掉再放一次，其餘的不該陪葬
    loop {
        if picked.is_empty() {
            break;
        }
        let done: Vec<PathBuf> = picked.iter().map(|i| i.original_path()).collect();
        match trash::os_limited::restore_all(picked.drain(..)) {
            Ok(()) => {
                restored.extend(done);
                break;
            }
            Err(trash::Error::RestoreCollision {
                path,
                remaining_items,
            }) => {
                errs.push(format!("{}：原位置已經有同名檔案，沒有放回去", path.display()));
                picked = remaining_items
                    .into_iter()
                    .filter(|i| i.original_path() != path)
                    .collect();
            }
            Err(e) => {
                errs.push(format!("放回原位失敗（{e}）"));
                break;
            }
        }
    }
    (restored, errs)
}

/// 回收筒項目真正的檔名。
///
/// Windows 給的 `name` 是檔案總管的顯示名稱，會照「隱藏已知檔案類型的
/// 副檔名」這個系統設定把 `.jpg`／`.txt` 去掉；但 `id`（回收筒裡那個
/// `$R…` 檔的路徑）的副檔名是真的，從那邊補回來。名字本來就帶著同一個
/// 副檔名（設定沒開）就原樣用
#[cfg(any(windows, target_os = "linux"))]
fn trash_item_name(item: &trash::TrashItem) -> std::ffi::OsString {
    let Some(ext) = Path::new(&item.id).extension() else {
        return item.name.clone();
    };
    let already = Path::new(&item.name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case(ext));
    if already {
        return item.name.clone();
    }
    let mut name = item.name.clone();
    name.push(".");
    name.push(ext);
    name
}

/// macOS 版的「放回」。
///
/// `trash` 套件的 `os_limited`（列出回收筒、把指定項目放回）明確排除 macOS，
/// 所以這裡自己來。做得到的原因是 macOS 的垃圾桶很單純：檔案是原名搬進去的，
/// 照原始路徑的檔名去那顆磁碟的垃圾桶資料夾找，搬回原位即可。
///
/// **同名不等於同一份**：垃圾桶裡已經有同名檔案時，macOS 把**新丟進去的**
/// 改名（加時間，像「照片 下午3.21.07.jpg」），原名留給舊的。照名字找到的
/// 就是更早刪的另一個檔案——不同資料夾裡的 IMG_0001.jpg 很常見。所以放回
/// 之前拿丟的時候記下的 `(裝置, inode)` 比對（見 [`Trashed`]；放進回收筒是
/// 同一顆磁碟內的 rename，inode 不變），不是同一份就明白回報、不動它。
/// 改過名的那份這裡找不到（沒有完整磁碟取用權列不了垃圾桶），請使用者到
/// Finder 放回
#[cfg(target_os = "macos")]
pub fn restore(items: &[Trashed]) -> (Vec<PathBuf>, Vec<String>) {
    use std::os::unix::fs::MetadataExt;
    let mut restored: Vec<PathBuf> = Vec::new();
    let mut errs: Vec<String> = Vec::new();
    for (i, t) in items.iter().enumerate() {
        let p = &t.path;
        // 同一個路徑在清單裡出現兩次時，第二次本來就該撲空，不算錯誤
        if items[..i].iter().any(|q| norm(&q.path) == norm(p)) {
            continue;
        }
        let Some(name) = p.file_name() else {
            errs.push(format!("{}：路徑沒有檔名", p.display()));
            continue;
        };
        let Some(dir) = trash_dir_for(p) else {
            errs.push(format!("{}：找不到這顆磁碟的垃圾桶資料夾", p.display()));
            continue;
        };
        let from = dir.join(name);
        if !from.exists() {
            errs.push(format!(
                "{}：資源回收筒裡找不到（可能已經被清空）",
                p.display()
            ));
            continue;
        }
        // 同名不等於同一份（見上面的說明）：身分對不上就不動它
        let have = fs::symlink_metadata(&from).ok().map(|m| (m.dev(), m.ino()));
        match (t.id, have) {
            (Some(want), Some(have)) if want == have => {}
            (None, _) => {
                errs.push(format!(
                    "{}：丟的時候沒能記下檔案身分，不敢照名字亂放；請到 Finder 的垃圾桶自己放回",
                    p.display()
                ));
                continue;
            }
            _ => {
                errs.push(format!(
                    "{}：回收筒裡的同名檔案不是這次丟的那一份（大概是更早刪的），沒有動它；\
                     這次丟的被系統改了名，請到 Finder 的垃圾桶自己放回",
                    p.display()
                ));
                continue;
            }
        }
        if p.exists() {
            errs.push(format!(
                "{}：原位置已經有同名檔案，沒有放回去",
                p.display()
            ));
            continue;
        }
        // 刪完檔案時空掉的資料夾也被收掉了（見 prune_empty_dirs），先建回來
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        match fs::rename(&from, p) {
            Ok(()) => restored.push(p.clone()),
            Err(e) => errs.push(format!("{}：放回原位失敗（{e}）", p.display())),
        }
    }
    (restored, errs)
}

/// 這個路徑上的檔案被丟掉之後會進哪個垃圾桶資料夾。
///
/// macOS 的垃圾桶是**分磁碟**的：外接磁碟丟掉的東西進那顆磁碟自己的
/// `/Volumes/<卷名>/.Trashes/<uid>/`，不會進使用者的 `~/.Trash`，Finder 的
/// 垃圾桶也常常不顯示它們。備份模組正好都在外接磁碟之間搬照片，這是主要情況
#[cfg(target_os = "macos")]
fn trash_dir_for(p: &Path) -> Option<PathBuf> {
    if let Ok(rest) = p.strip_prefix("/Volumes") {
        if let Some(vol) = rest.components().next() {
            let uid = current_uid()?;
            return Some(
                Path::new("/Volumes")
                    .join(vol)
                    .join(".Trashes")
                    .join(uid.to_string()),
            );
        }
    }
    // 其餘（開機磁碟）走使用者自己的垃圾桶
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".Trash"))
}

/// 目前使用者的 uid。專案沒有引入 libc，改用 `$HOME` 這個一定屬於自己的
/// 目錄的擁有者來取
#[cfg(target_os = "macos")]
fn current_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    let home = std::env::var_os("HOME")?;
    fs::metadata(home).ok().map(|md| md.uid())
}

/// 建出 `rel` 這個檔案需要的每一層目的資料夾，並讓每一層的隱藏／系統屬性
/// 跟來源那一層一致（見 [`copy_dir_attrs`]）
fn create_dirs_for(src_root: &Path, dst_root: &Path, rel: &Path) -> Result<(), String> {
    let fail = |e: std::io::Error| format!("{}：無法建立資料夾（{e}）", rel.display());
    // 目的的根自己可能還不存在（第一次備份）
    if !dst_root.is_dir() {
        fs::create_dir_all(dst_root).map_err(fail)?;
    }
    let Some(parent) = rel.parent() else {
        return Ok(());
    };
    let mut cur = PathBuf::new();
    for comp in parent.components() {
        cur.push(comp);
        let d = dst_root.join(&cur);
        if !d.is_dir() {
            fs::create_dir(&d).map_err(fail)?;
        }
        copy_dir_attrs(&src_root.join(&cur), &d);
    }
    Ok(())
}

fn copy_file(
    from: &Path,
    to: &Path,
    rel: &Path,
    on_bytes: &mut dyn FnMut(u64),
) -> Result<(), String> {
    // 舊檔帶唯讀屬性時 fs::copy 會失敗（從光碟或記憶卡拷出來的照片常帶著）。
    // 要覆蓋的既然是舊的那一份，先把旗標拿掉再蓋
    if let Ok(md) = fs::metadata(to) {
        let mut perm = md.permissions();
        if perm.readonly() {
            perm.set_readonly(false);
            let _ = fs::set_permissions(to, perm);
        }
    }
    copy_with_progress(from, to, on_bytes)
        .map_err(|e| format!("{}：複製失敗（{e}）", rel.display()))?;
    // 修改時間一起帶過去，下次比對才認得出這兩份是同一個——不帶的話新拷的
    // 那份永遠比較新，每次備份都要再抄一遍。Windows
    // 的 CopyFileEx 本來就會帶，其他平台不會，統一補一次。補不成不算失敗，
    // 檔案內容已經對了
    if let Ok(t) = fs::metadata(from).and_then(|md| md.modified()) {
        if let Ok(f) = fs::File::options().write(true).open(to) {
            let _ = f.set_modified(t);
        }
    }
    Ok(())
}

/// 拷一個檔案，途中回報已經拷了幾個位元組。
///
/// 直接叫 `CopyFileExW`：`fs::copy` 在 Windows 上底下也是它（旗標同樣是 0），
/// 屬性、修改時間、附屬資料流的處理都一樣，只是多接一個進度回呼。
/// **不在途中中止**：中止會讓 Windows 把目的檔刪掉，而「更新」那幾件的目的檔
/// 是舊版本——拷到一半按中止，舊的那份也沒了。中止照舊在檔案與檔案之間生效
#[cfg(windows)]
fn copy_with_progress(
    from: &Path,
    to: &Path,
    on_bytes: &mut dyn FnMut(u64),
) -> std::io::Result<()> {
    use std::ffi::c_void;
    type Routine = unsafe extern "system" fn(
        i64,
        i64,
        i64,
        i64,
        u32,
        u32,
        isize,
        isize,
        *mut c_void,
    ) -> u32;
    extern "system" {
        fn CopyFileExW(
            from: *const u16,
            to: *const u16,
            progress: Option<Routine>,
            data: *mut c_void,
            cancel: *mut i32,
            flags: u32,
        ) -> i32;
    }
    /// 每拷完一塊（約 1MB）Windows 就叫一次；`data` 是下面那個回呼
    unsafe extern "system" fn routine(
        _total: i64,
        done: i64,
        _stream_size: i64,
        _stream_done: i64,
        _stream: u32,
        _reason: u32,
        _src: isize,
        _dst: isize,
        data: *mut c_void,
    ) -> u32 {
        let cb = &mut *(data as *mut &mut dyn FnMut(u64));
        cb(done.max(0) as u64);
        0 // PROGRESS_CONTINUE
    }
    let (f, t) = (wide_path(from), wide_path(to));
    let mut cb: &mut dyn FnMut(u64) = on_bytes;
    let ok = unsafe {
        CopyFileExW(
            f.as_ptr(),
            t.as_ptr(),
            Some(routine),
            &mut cb as *mut &mut dyn FnMut(u64) as *mut c_void,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok == 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// 路徑轉成 Windows API 吃的寬字元（結尾補 0）。
///
/// 超過 MAX_PATH 的長路徑要加 `\\?\` 才拷得動——`fs::copy` 自己會補，
/// 改成直接叫 API 之後得自己來，不然資料夾層數一深就「找不到路徑」。
/// 短路徑原樣送，不去改它
#[cfg(windows)]
fn wide_path(p: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    let raw: Vec<u16> = p.as_os_str().encode_wide().collect();
    let bs = b'\\' as u16;
    let mut out: Vec<u16> = Vec::with_capacity(raw.len() + 9);
    if raw.len() >= 248 && p.is_absolute() {
        let already = raw.starts_with(&[bs, bs, b'?' as u16, bs]);
        if already {
            // 本來就是 \\?\ 開頭
        } else if raw.starts_with(&[bs, bs]) {
            // 網路路徑 \\server\share → \\?\UNC\server\share
            out.extend(r"\\?\UNC".encode_utf16());
            out.extend_from_slice(&raw[1..]);
            out.push(0);
            return out;
        } else {
            out.extend(r"\\?\".encode_utf16());
        }
    }
    out.extend_from_slice(&raw);
    out.push(0);
    out
}

/// 其他平台照舊用 `fs::copy`（macOS 底下是 clonefile／fcopyfile，會把延伸
/// 屬性一起帶過去，自己一塊一塊拷就沒了），拷完一次報整個檔案
#[cfg(not(windows))]
fn copy_with_progress(
    from: &Path,
    to: &Path,
    on_bytes: &mut dyn FnMut(u64),
) -> std::io::Result<()> {
    let n = fs::copy(from, to)?;
    on_bytes(n);
    Ok(())
}

/// 刪完多餘的檔案後，把目的資料夾裡「來源沒有、而且已經空了」的資料夾也
/// 收掉。只刪檔案會留下一地空殼，看起來像沒清乾淨。
///
/// 「空了」包含**只剩隱藏／雜檔**的情況（見 [`is_junk`]）：那些檔案不進待辦
/// 清單，所以刪完使用者看得到的東西之後，資料夾在檔案總管裡已經是空的，
/// 卻因為裡面還有 `._原檔名` 這種東西而刪不掉——整個資料夾本來就要消失了，
/// 那幾個也一起丟回收筒。
///
/// 回傳順手丟進資源回收筒的雜檔（「還原」要連它們一起放回去）
pub fn prune_empty_dirs(src_root: &Path, dst_root: &Path, cancel: &AtomicBool) -> Vec<Trashed> {
    // 先把所有子資料夾收齊，再由深到淺刪——巢狀的空殼才會一層一層收掉
    let mut trashed: Vec<Trashed> = Vec::new();
    let mut all: Vec<PathBuf> = Vec::new();
    let mut stack: Vec<PathBuf> = vec![PathBuf::new()];
    while let Some(rel) = stack.pop() {
        if cancel.load(Ordering::Relaxed) {
            return trashed;
        }
        let Ok(rd) = fs::read_dir(dst_root.join(&rel)) else {
            continue;
        };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() && !ft.is_symlink() {
                let child = rel.join(e.file_name());
                stack.push(child.clone());
                all.push(child);
            }
        }
    }
    all.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for rel in all {
        // 來源也有這個資料夾就留著：它只是這次剛好沒東西，不是多出來的
        if src_root.join(&rel).is_dir() {
            continue;
        }
        let dir = dst_root.join(&rel);
        // 只剩雜檔時把它們也收掉。有任何一個「看得見」的東西（含子資料夾）
        // 就整個放棄——底下的 remove_dir 會失敗，資料夾原樣留著
        if let Ok(rd) = fs::read_dir(&dir) {
            let mut junk: Vec<PathBuf> = Vec::new();
            let only_junk = rd.flatten().all(|e| {
                let is_file = e.file_type().is_ok_and(|ft| ft.is_file() && !ft.is_symlink());
                if is_file && is_junk(&e) {
                    junk.push(e.path());
                    true
                } else {
                    false
                }
            });
            if only_junk {
                for p in junk {
                    if let Ok(t) = trash_file(&p) {
                        trashed.push(t);
                    }
                }
            }
        }
        // 裡面還有東西的話 remove_dir 自己會擋下來，失敗不必回報
        let _ = fs::remove_dir(&dir);
    }
    trashed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// 在暫存區開一個乾淨的測試資料夾
    fn tmp(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("p2v_backup_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// 寫一個檔案並指定修改時間（`secs_ago` 是相對於現在往前推幾秒）
    fn write_at(path: &Path, body: &str, secs_ago: u64) {
        if let Some(d) = path.parent() {
            fs::create_dir_all(d).unwrap();
        }
        let f = fs::File::create(path).unwrap();
        (&f).write_all(body.as_bytes()).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(secs_ago))
            .unwrap();
    }

    fn kinds(plan: &Plan) -> HashMap<String, Kind> {
        plan.actions
            .iter()
            .map(|a| (a.rel.to_string_lossy().replace('\\', "/"), a.kind))
            .collect()
    }

    /// 拷的途中要一直回報位元組（剩餘時間靠它），內容、修改時間照舊；
    /// 改成直接叫 CopyFileExW 之後，超過 260 字的長路徑也要拷得動
    #[test]
    fn copy_reports_bytes_and_handles_long_paths() {
        let root = tmp("progress");
        let src = root.join("src");
        let deep: PathBuf = (0..12).map(|i| format!("很深的一層資料夾_{i:02}_abcdefghij")).collect();
        let rel = deep.join("影片.mp4");
        let body: Vec<u8> = (0..3_500_000u32).map(|i| (i % 251) as u8).collect();
        fs::create_dir_all(src.join(&deep)).unwrap();
        fs::write(src.join(&rel), &body).unwrap();
        let t = SystemTime::now() - Duration::from_secs(3600);
        fs::File::options()
            .write(true)
            .open(src.join(&rel))
            .unwrap()
            .set_modified(t)
            .unwrap();
        let dst = root.join("dst");
        assert!(dst.join(&rel).as_os_str().len() > 300, "要真的超過 MAX_PATH");
        let act = Action {
            rel: rel.clone(),
            kind: Kind::Copy,
            bytes: body.len() as u64,
        };
        let mut seen: Vec<u64> = Vec::new();
        apply_with_progress(&act, &src, &dst, true, &mut |b| seen.push(b)).unwrap();
        assert_eq!(fs::read(dst.join(&rel)).unwrap(), body);
        assert_eq!(seen.last().copied(), Some(body.len() as u64), "最後要報到整個檔案");
        assert!(seen.windows(2).all(|w| w[0] <= w[1]), "回報的數字只會往上");
        #[cfg(windows)]
        assert!(seen.len() > 2, "Windows 上大檔要在途中回報，不是拷完才報：{seen:?}");
        let got = fs::metadata(dst.join(&rel)).unwrap().modified().unwrap();
        let diff = got
            .duration_since(t)
            .unwrap_or_else(|e| e.duration());
        assert!(diff < Duration::from_secs(2), "修改時間要帶過去");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn only_the_destination_is_ever_written() {
        // 來源新就蓋過去、沒有的直接拷、目的多出來的另外列；
        // **目的比較新的那一份原封不動**——來源資料夾一個字都不會被改到
        let root = tmp("plan");
        let src = root.join("src");
        let dst = root.join("dst");
        write_at(&src.join("來源比較新.txt"), "new", 0);
        write_at(&dst.join("來源比較新.txt"), "old", 600);
        write_at(&src.join("目的比較新.txt"), "舊的留著", 600);
        write_at(&dst.join("目的比較新.txt"), "new", 0);
        write_at(&src.join("只有來源有.txt"), "a", 0);
        write_at(&dst.join("只有目的有.txt"), "b", 0);
        // 同時間、同內容＝同一份，不該被排進待辦
        write_at(&src.join("兩邊一樣.txt"), "same", 300);
        write_at(&dst.join("兩邊一樣.txt"), "same", 300);

        let p = plan(&src, &dst, true, true, &AtomicBool::new(false)).unwrap();
        let got = kinds(&p);
        assert_eq!(got.get("來源比較新.txt"), Some(&Kind::Update));
        assert_eq!(got.get("只有來源有.txt"), Some(&Kind::Copy));
        assert_eq!(got.get("只有目的有.txt"), Some(&Kind::Extra));
        assert_eq!(got.get("目的比較新.txt"), None, "目的比較新的不能排進待辦");
        assert_eq!(got.len(), 3, "兩邊一樣的那個也不該被排進待辦");
        assert_eq!(p.same, 1);
        let newer: Vec<_> = p.newer_dst.iter().map(|f| (f.rel.clone(), f.bytes)).collect();
        assert_eq!(
            newer,
            [(PathBuf::from("目的比較新.txt"), 3)],
            "目的比較新的要另外列出是哪一個，大小寫目的那一份"
        );

        // 整批做完，來源那一份還是原來的內容
        for a in &p.actions {
            apply(a, &src, &dst, false).unwrap();
        }
        assert_eq!(
            fs::read_to_string(src.join("目的比較新.txt")).unwrap(),
            "舊的留著",
            "不能反過來動到來源"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn turning_off_keep_newer_overwrites_the_newer_destination_copy() {
        // 取消「不覆蓋目的比較新的檔案」時，目的那份比較新的要改成排進待辦
        // （Kind::Overwrite），做完內容以來源為準。清單上要分得出來是哪幾個
        // ——這是唯一會讓比較新的內容消失、又進不了資源回收筒的一種
        let root = tmp("keep_newer");
        let src = root.join("src");
        let dst = root.join("dst");
        write_at(&src.join("目的比較新.txt"), "來源這份才是對的", 600);
        write_at(&dst.join("目的比較新.txt"), "被別的程式改過", 0);
        // 一般的更新（來源比較新）不受這個開關影響，還是算 Update
        write_at(&src.join("來源比較新.txt"), "new", 0);
        write_at(&dst.join("來源比較新.txt"), "old", 600);

        let keep = plan(&src, &dst, true, true, &AtomicBool::new(false)).unwrap();
        assert_eq!(keep.newer_dst.len(), 1, "預設要原封不動留著");
        assert_eq!(keep.count(Kind::Overwrite), 0);

        let p = plan(&src, &dst, true, false, &AtomicBool::new(false)).unwrap();
        let got = kinds(&p);
        assert_eq!(got.get("目的比較新.txt"), Some(&Kind::Overwrite));
        assert_eq!(got.get("來源比較新.txt"), Some(&Kind::Update), "一般更新不受影響");
        assert!(p.newer_dst.is_empty(), "已經排進待辦了就不能再算一份，數字會兜不起來");

        for a in &p.actions {
            apply(a, &src, &dst, true).unwrap();
        }
        assert_eq!(
            fs::read_to_string(dst.join("目的比較新.txt")).unwrap(),
            "來源這份才是對的",
            "確認過就是要用來源蓋回去"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn copy_keeps_mtime_so_the_next_run_has_nothing_to_do() {
        // 拷過去的那份若帶著「現在」的時間，下一輪比對它永遠比來源新，
        // 於是每一批都被算成「目的比較新」而整批跳過，備份看起來沒在做事。
        // 跑第二次應該是「一件都不用做」，而且是因為兩邊真的一樣
        let root = tmp("mtime");
        let src = root.join("src");
        let dst = root.join("dst");
        write_at(&src.join("子資料夾/照片.jpg"), "xxxx", 3600);
        fs::create_dir_all(&dst).unwrap();

        let cancel = AtomicBool::new(false);
        let p = plan(&src, &dst, true, true, &cancel).unwrap();
        assert_eq!(p.actions.len(), 1);
        apply(&p.actions[0], &src, &dst, true).unwrap();
        assert_eq!(
            fs::read_to_string(dst.join("子資料夾/照片.jpg")).unwrap(),
            "xxxx",
            "子資料夾要跟著建起來"
        );

        let p2 = plan(&src, &dst, true, true, &cancel).unwrap();
        assert!(p2.actions.is_empty(), "第二次應該一件都不用做");
        assert_eq!(p2.same, 1);

        let _ = fs::remove_dir_all(&root);
    }

    /// 同名不等於同一份（見 [`restore`] 的說明）。這條釘住的是資料安全：
    /// 放回錯的檔案還回報成功，比放不回來糟得多。
    ///
    /// 跑完會在垃圾桶留一個改過名的「同名探針_<pid> <時間>.txt」：那是系統
    /// 改的名，沒有完整磁碟取用權從這裡列不到、也就清不掉；清垃圾桶就沒了
    #[cfg(target_os = "macos")]
    #[test]
    fn 同名檔案先後丟兩次_放回的不能是舊的那份() {
        let root = tmp("samename");
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(&src).unwrap();
        let rel = PathBuf::from("spring").join(format!("同名探針_{}.txt", std::process::id()));
        let file = dst.join(&rel);
        let act = Action {
            rel: rel.clone(),
            kind: Kind::Extra,
            bytes: 3,
        };

        write_at(&file, "OLD", 0);
        let old = apply(&act, &src, &dst, false).unwrap().unwrap();
        write_at(&file, "NEW", 0);
        let new = apply(&act, &src, &dst, false).unwrap().unwrap();
        assert!(!file.exists());
        assert_ne!(old.id, new.id, "兩份是不同的檔案，身分不能一樣");

        // 要放回的是 NEW，但垃圾桶裡掛著原名的是 OLD：不能動它、要講清楚
        let (back, errs) = restore(&[new.clone()]);
        assert!(back.is_empty(), "放回了不該放的：{back:?}");
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("不是這次丟的"), "{}", errs[0]);
        assert!(!file.exists(), "原位不該出現任何東西");

        // 反過來拿 OLD 自己的紀錄就放得回來——身分對得上
        let (back, errs) = restore(&[old.clone()]);
        assert_eq!(errs, Vec::<String>::new());
        assert_eq!(back, vec![file.clone()]);
        assert_eq!(fs::read_to_string(&file).unwrap(), "OLD");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn extra_files_go_to_the_recycle_bin_and_come_back() {
        // 「保留目的資料夾多餘的檔案」是使用者唯一會踩到刪除的地方：
        // 勾著的時候一個檔案都不能少；沒勾時刪掉的要進資源回收筒，
        // 而且**連被收掉的空資料夾一起**放得回原位
        let root = tmp("extra");
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(&src).unwrap();
        // 檔名帶 pid：垃圾桶裡若已經有同名的舊檔（上一次跑留下的），macOS 會把
        // 這次丟進去的改名，restore 照原名去找就會抓到舊的那個——而舊檔是別的
        // 程序丟的，TCC 不讓這個程序碰它，rename 直接 EPERM。名字唯一就不會撞
        let rel = PathBuf::from("spring").join(format!("多出來的_{}.txt", std::process::id()));
        let file = dst.join(&rel);
        write_at(&file, "x", 0);
        let act = Action {
            rel,
            kind: Kind::Extra,
            bytes: 1,
        };

        apply(&act, &src, &dst, true).unwrap();
        assert!(file.exists(), "勾了保留就不能刪");

        let gone = apply(&act, &src, &dst, false)
            .unwrap()
            .expect("沒勾保留要回報真的丟進回收筒的那個檔案");
        assert!(!file.exists(), "沒勾保留才刪掉");
        assert_eq!(gone.path, file);
        // 刪完連空掉的資料夾也收走，放回來時要自己把它建回去
        prune_empty_dirs(&src, &dst, &AtomicBool::new(false));
        assert!(!dst.join("spring").exists(), "測試前提：空資料夾已經被收掉");

        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        {
            let (back, errs) = restore(&[gone.clone()]);
            assert_eq!(errs, Vec::<String>::new(), "放回去不該出錯");
            assert_eq!(back, vec![file.clone()]);
            assert_eq!(fs::read_to_string(&file).unwrap(), "x", "要從回收筒放回原位");

            // 回收筒裡已經沒有它了：再放一次要講清楚找不到，不能裝作成功
            let (back, errs) = restore(&[gone.clone()]);
            assert!(back.is_empty());
            assert_eq!(errs.len(), 1, "找不到要有一條錯誤");
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn a_missing_destination_is_created_under_the_picked_folder() {
        // 「備份 F:\2025_鳥_精選 到 O:\」講的是 O:\2025_鳥_精選。那個資料夾
        // 還不存在時不能當成錯誤擋下來——整批都是「新增」，做的時候建起來
        let root = tmp("target");
        let src = root.join("2025_鳥_精選");
        let picked = root.join("備份碟");
        write_at(&src.join("IMG_001.jpg"), "aaa", 0);
        fs::create_dir_all(&picked).unwrap();

        let dst = target(&src, &picked);
        assert_eq!(dst, picked.join("2025_鳥_精選"));
        assert!(!dst.exists(), "測試前提：那個資料夾還不存在");
        validate(&src, &dst).expect("還不存在的目的資料夾不該被擋下來");
        // 使用者直接挑到那一個時就用它，不能再往下多套一層同名資料夾
        assert_eq!(
            target(&src, &dst),
            dst,
            "挑的目的資料夾自己就叫這個名字，不該變成 …\\2025_鳥_精選\\2025_鳥_精選"
        );

        let p = plan(&src, &dst, true, true, &AtomicBool::new(false)).unwrap();
        assert_eq!(kinds(&p).get("IMG_001.jpg"), Some(&Kind::Copy));
        apply(&p.actions[0], &src, &dst, true).unwrap();
        assert_eq!(
            fs::read_to_string(dst.join("IMG_001.jpg")).unwrap(),
            "aaa",
            "資料夾要跟著建出來"
        );

        // 挑的位置本身不見了（隨身碟被拔掉）就要擋
        let _ = fs::remove_dir_all(&picked);
        assert!(validate(&src, &dst).is_err(), "上一層都不在了要擋");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn files_the_explorer_hides_are_treated_as_absent() {
        // 從 Mac 拷照片到外接碟，每張旁邊會多一個 ._原檔名 的附屬檔（帶隱藏
        // 屬性，檔案總管看不到）。使用者在 spring 裡看到 3 張照片，程式卻說
        // 有 6 個檔案要處理——看不到的東西不該進待辦清單
        let root = tmp("junk");
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(&src).unwrap();
        write_at(&dst.join("A1208228.jpg"), "photo", 0);
        write_at(&dst.join("._A1208228.jpg"), "resource fork", 0);
        write_at(&dst.join(".DS_Store"), "finder", 0);
        // 隱藏屬性本身不是排除的理由：Lightroom 目錄庫裡的 PackageIcon.ico
        // 與 desktop.ini 都是隱藏的，卻是那個資料夾的一部分，要照樣備份
        write_at(&dst.join("PackageIcon.ico"), "icon", 0);
        write_at(&dst.join("desktop.ini"), "[.ShellClassInfo]", 0);
        #[cfg(windows)]
        {
            let out = std::process::Command::new("attrib")
                .arg("+H")
                .arg(dst.join("PackageIcon.ico"))
                .output();
            assert!(out.is_ok(), "設定隱藏屬性失敗");
        }

        let p = plan(&src, &dst, true, true, &AtomicBool::new(false)).unwrap();
        let got = kinds(&p);
        assert_eq!(got.get("A1208228.jpg"), Some(&Kind::Extra), "看得到的照片照列");
        assert_eq!(
            got.get("PackageIcon.ico"),
            Some(&Kind::Extra),
            "隱藏但有意義的檔案要照算"
        );
        assert_eq!(got.get("desktop.ini"), Some(&Kind::Extra), "自訂圖示的另一半");
        assert_eq!(got.len(), 3, "._ 附屬檔與 .DS_Store 不該出現在清單上");
        assert_eq!(p.ignored.len(), 2, "略過幾個要算出來給畫面交代");

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn a_catalog_folder_keeps_its_custom_icon() {
        // Lightroom 目錄庫的自訂圖示要兩個條件同時成立：資料夾帶系統屬性、
        // 裡面有 desktop.ini（還有它指到的 PackageIcon.ico）。少一個就不對
        use std::os::windows::fs::MetadataExt;
        const SYSTEM: u32 = 0x4;
        let root = tmp("lrcat");
        let src = root.join("src");
        let dst = root.join("dst");
        let cat = src.join("spring.lrcat-data");
        write_at(&cat.join("db.bin"), "catalog", 0);
        write_at(&cat.join("PackageIcon.ico"), "icon", 0);
        write_at(&cat.join("desktop.ini"), "[.ShellClassInfo]", 0);
        // 目的那一份先建成一般屬性的資料夾：上一版程式就是這樣留下來的，
        // 屬性只在「新建時」補的話，這些永遠不會被修好
        fs::create_dir_all(dst.join("spring.lrcat-data")).unwrap();
        for (flag, path) in [("+S", &cat), ("+H", &cat.join("desktop.ini"))] {
            let out = std::process::Command::new("attrib").arg(flag).arg(path).output();
            assert!(out.is_ok(), "設定屬性失敗");
        }

        let cancel = AtomicBool::new(false);
        let p = plan(&src, &dst, true, true, &cancel).unwrap();
        assert_eq!(p.actions.len(), 3, "目錄庫的三個檔案都要備份");
        for a in &p.actions {
            apply(a, &src, &dst, true).unwrap();
        }

        let out = dst.join("spring.lrcat-data");
        assert_eq!(fs::read_to_string(out.join("db.bin")).unwrap(), "catalog");
        assert!(out.join("PackageIcon.ico").is_file(), "圖示檔要拷過去");
        assert!(out.join("desktop.ini").is_file(), "自訂圖示的設定檔要拷過去");
        assert!(
            fs::metadata(&out).unwrap().file_attributes() & SYSTEM != 0,
            "已經存在的資料夾也要補上系統屬性，否則自訂圖示不會生效"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(windows)]
    #[test]
    fn a_system_folder_that_is_not_hidden_still_gets_backed_up() {
        // Lightroom 的 xxx Previews.lrdata、xxx.lrcat-data 是**資料夾**，帶著
        // 系統屬性（資料夾要掛自訂圖示就得帶）但沒有隱藏屬性，在檔案總管裡
        // 看得見。把「隱藏或系統」都當成不存在的話，整個目錄庫會悄悄漏掉
        // 不備份——條件必須是「有隱藏屬性」才算
        let root = tmp("sysdir");
        let src = root.join("src");
        let dst = root.join("dst");
        write_at(&src.join("spring.lrcat-data/db.bin"), "catalog", 0);
        fs::create_dir_all(&dst).unwrap();
        let out = std::process::Command::new("attrib")
            .arg("+S")
            .arg(src.join("spring.lrcat-data"))
            .output();
        assert!(out.is_ok(), "設定系統屬性失敗");

        let p = plan(&src, &dst, true, true, &AtomicBool::new(false)).unwrap();
        assert_eq!(
            kinds(&p).get("spring.lrcat-data/db.bin"),
            Some(&Kind::Copy),
            "看得見的系統資料夾要照樣備份"
        );
        assert!(p.ignored.is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn kept_extras_do_not_count_as_work_to_do() {
        // 「目的地多餘檔案 82（保留）、相同 82」＝一個檔案都不會動。
        // 這時「開始備份」要是暗的，按了才不會是比一次然後什麼也沒發生
        let root = tmp("todo");
        let src = root.join("src");
        let dst = root.join("dst");
        write_at(&src.join("兩邊都有.txt"), "x", 300);
        write_at(&dst.join("兩邊都有.txt"), "x", 300);
        write_at(&dst.join("只有目的有.txt"), "y", 0);

        let p = plan(&src, &dst, true, true, &AtomicBool::new(false)).unwrap();
        assert_eq!(p.count(Kind::Extra), 1);
        assert_eq!(p.same, 1);
        assert_eq!(p.todo(true), 0, "勾了保留就一件事都不用做");
        assert_eq!(p.todo(false), 1, "沒勾保留就要刪那一個");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn nested_folders_are_rejected_before_anything_is_copied() {
        // 目的在來源底下時，拷進去的東西下一輪又被當成來源的內容，
        // 會一路拷到磁碟滿。要在開始之前就擋掉
        let root = tmp("nest");
        let src = root.join("src");
        let inner = src.join("備份");
        fs::create_dir_all(&inner).unwrap();
        assert!(validate(&src, &inner).is_err(), "目的在來源裡面要擋");
        assert!(validate(&inner, &src).is_err(), "來源在目的裡面要擋");
        assert!(validate(&src, &src).is_err(), "同一個資料夾要擋");
        // 目的挑到來源的上一層時，實際寫入的位置就是來源自己——還沒建立的
        // 路徑一樣要算得出包含關係，不然這一條會漏掉
        assert!(
            validate(&src, &target(&src, &root)).is_err(),
            "目的算出來等於來源自己要擋"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn subfolders_are_skipped_when_recursion_is_off() {
        // 「含子資料夾」關掉時只比對這一層：子資料夾裡的東西既不拷過去，
        // 也不能被當成「目的多出來的」而刪掉
        let root = tmp("flat");
        let src = root.join("src");
        let dst = root.join("dst");
        write_at(&src.join("這一層.txt"), "a", 0);
        write_at(&src.join("裡面/深的.txt"), "b", 0);
        write_at(&dst.join("裡面/深的.txt"), "b", 0);

        let p = plan(&src, &dst, false, true, &AtomicBool::new(false)).unwrap();
        let got = kinds(&p);
        assert_eq!(got.get("這一層.txt"), Some(&Kind::Copy));
        assert_eq!(got.len(), 1, "只該看這一層");

        let _ = fs::remove_dir_all(&root);
    }

    /// macOS 的垃圾桶分磁碟：外接碟丟掉的東西不會進 ~/.Trash，而在那顆碟
    /// 自己的 .Trashes 裡。備份模組正好都在外接碟之間搬照片，這條找錯地方
    /// 就等於使用者的檔案再也放不回去
    #[cfg(target_os = "macos")]
    #[test]
    fn 外接磁碟的垃圾桶在那顆磁碟自己身上() {
        let ext = trash_dir_for(Path::new("/Volumes/Cru P510 2T/相簿/A1.jpg")).unwrap();
        assert!(
            ext.starts_with("/Volumes/Cru P510 2T/.Trashes"),
            "外接碟應該用自己的垃圾桶：{}",
            ext.display()
        );
        let boot = trash_dir_for(Path::new("/Users/me/Pictures/A1.jpg")).unwrap();
        assert!(
            boot.ends_with(".Trash"),
            "開機碟應該用使用者的垃圾桶：{}",
            boot.display()
        );
    }

    #[test]
    fn pruning_only_removes_empty_folders_the_source_does_not_have() {
        // 刪掉多餘檔案後留下的空殼要收掉，但來源也有的那個資料夾要留著
        // ——它只是這次剛好沒東西，不是多出來的
        let root = tmp("prune");
        let src = root.join("src");
        let dst = root.join("dst");
        fs::create_dir_all(src.join("兩邊都有")).unwrap();
        fs::create_dir_all(dst.join("兩邊都有")).unwrap();
        fs::create_dir_all(dst.join("多出來的/更裡面")).unwrap();
        write_at(&dst.join("還有東西/檔案.txt"), "x", 0);
        // 照片刪光後只剩 Mac 留下的附屬檔：在檔案總管裡看起來已經是空的，
        // 不把它們一起收掉的話 remove_dir 會失敗，資料夾就留在那裡
        write_at(&dst.join("spring/._A1208228.jpg"), "resource fork", 0);
        // 第二個雜檔在 macOS 上不用假的 .DS_Store：內容不是系統認得的格式時，
        // 丟回收筒那一下系統會自己把它收掉、再回報「檔案不存在」——資料夾
        // 收得掉，但回報的件數少一個（真的 .DS_Store 會正常丟進去、算得到，
        // 只是測試裡造不出一個真的）。Finder 那條路更糟，CI 上時紅時綠
        #[cfg(not(target_os = "macos"))]
        write_at(&dst.join("spring/.DS_Store"), "finder", 0);
        #[cfg(target_os = "macos")]
        write_at(&dst.join("spring/Thumbs.db"), "thumbnails", 0);

        let trashed = prune_empty_dirs(&src, &dst, &AtomicBool::new(false));
        assert!(dst.join("兩邊都有").is_dir(), "來源也有的空資料夾要留著");
        assert!(!dst.join("多出來的").exists(), "巢狀的空殼要一路收掉");
        assert!(dst.join("還有東西").is_dir(), "裡面有檔案的不能刪");
        // 紅掉時把「還留著什麼、丟掉了什麼」一起印出來：只在 CI 上紅的話，
        // 光看這一行分不出是哪個檔案沒丟成、還是有人又寫了東西進去
        let left: Vec<String> = fs::read_dir(dst.join("spring"))
            .map(|rd| rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        assert!(
            !dst.join("spring").exists(),
            "只剩雜檔的資料夾也要收掉；還留著 {left:?}，丟掉了 {trashed:?}"
        );
        // macOS 也是 2：不請 Finder 丟（見 trash_delete），它就不會在丟完之後
        // 又寫一個新的 .DS_Store 回去
        assert_eq!(trashed.len(), 2, "順手丟掉的雜檔要回報，還原才放得回來");

        let _ = fs::remove_dir_all(&root);
    }
}
