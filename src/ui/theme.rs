use glass_engineering_workbench::i18n::Language;
use gpui_kit::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

// Modern Slate & Deep Teal Design System
pub const CANVAS: u32 = 0xf4f7f9;
pub const SURFACE: u32 = 0xffffff;
pub const SURFACE_ALT: u32 = 0xf8fafc;
pub const NAV_BG: u32 = 0xf1f5f7;
pub const INK: u32 = 0x0f172a;
pub const MUTED: u32 = 0x64748b;
pub const LINE: u32 = 0xe2e8f0;
pub const LINE_STRONG: u32 = 0xcbd5e1;

pub const TEAL: u32 = 0x0d7a7e;
pub const TEAL_SOFT: u32 = 0xe6f4f4;
pub const AMBER_BG: u32 = 0xfef3c7;
pub const AMBER_INK: u32 = 0x92400e;
pub const RED_BG: u32 = 0xfee2e2;
pub const RED_INK: u32 = 0x991b1b;
pub const GREEN_BG: u32 = 0xdcfce7;
pub const GREEN_INK: u32 = 0x166534;
pub const BLUE_BG: u32 = 0xdbeafe;
pub const BLUE_INK: u32 = 0x1e40af;

// UI language: 0 = zh-TW (the source text), 1 = zh-CN, 2 = English, 3 = Japanese.
static ACTIVE_UI_LANG: AtomicU8 = AtomicU8::new(0);

pub fn set_active_ui_lang(lang: Language) {
    let v = match lang {
        Language::ZhTw => 0,
        Language::ZhCn => 1,
        Language::En => 2,
        Language::Ja => 3,
    };
    ACTIVE_UI_LANG.store(v, Ordering::Relaxed);
}

/// Phrase table from `locales/ui_phrases.txt` (zh-TW source -> English / Japanese). Strings are
/// translated AFTER formatting, longest source phrase first, so format placeholders split a
/// message into separate phrases. Adding a language means adding a column there.
struct PhraseTable {
    en: Vec<(String, String)>,
    ja: Vec<(String, String)>,
}

fn phrase_table() -> &'static PhraseTable {
    static TABLE: OnceLock<PhraseTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut en: Vec<(String, String)> = Vec::new();
        let mut ja: Vec<(String, String)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for line in include_str!("../../locales/ui_phrases.txt").lines() {
            let line = line.trim_end_matches('\r');
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split('¦');
            if let (Some(zh), Some(e), Some(j)) = (it.next(), it.next(), it.next()) {
                if zh.is_empty() || !seen.insert(zh.to_string()) {
                    continue;
                }
                en.push((zh.to_string(), e.to_string()));
                ja.push((zh.to_string(), j.to_string()));
            }
        }
        for v in [&mut en, &mut ja] {
            v.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()));
        }
        PhraseTable { en, ja }
    })
}

fn has_cjk(s: &str) -> bool {
    s.chars()
        .any(|c| ('\u{3000}'..='\u{9fff}').contains(&c) || ('\u{ff00}'..='\u{ffef}').contains(&c))
}

fn translate(raw: &str, table: &[(String, String)], english: bool) -> String {
    let mut s = raw.to_string();
    for (k, v) in table {
        if s.contains(k.as_str()) {
            s = s.replace(k.as_str(), v);
            if !has_cjk(&s) {
                break;
            }
        }
    }
    if english {
        s = s
            .replace('（', " (")
            .replace('）', ")")
            .replace('：', ": ")
            .replace('，', ", ")
            .replace('、', ", ")
            .replace('。', ". ");
    }
    s
}

/// Traditional -> Simplified characters used by the UI strings (character level; phrase fixes below).
const TC_SC: &[(char, char)] = &[
        ('與', '与'), ('預', '预'), ('測', '测'), ('設', '设'), ('計', '计'),
        ('優', '优'), ('視', '视'), ('覺', '觉'), ('專', '专'), ('數', '数'),
        ('據', '据'), ('庫', '库'), ('較', '较'), ('廠', '厂'), ('稱', '称'),
        ('準', '准'), ('編', '编'), ('輯', '辑'), ('載', '载'), ('訂', '订'),
        ('輸', '输'), ('調', '调'), ('風', '风'), ('險', '险'), ('儲', '储'),
        ('匯', '汇'), ('報', '报'), ('進', '进'), ('項', '项'), ('結', '结'),
        ('構', '构'), ('標', '标'), ('掃', '扫'), ('觀', '观'), ('實', '实'),
        ('驗', '验'), ('產', '产'), ('線', '线'), ('單', '单'), ('楊', '杨'),
        ('應', '应'), ('變', '变'), ('點', '点'), ('軟', '软'), ('熱', '热'),
        ('膨', '膨'), ('脹', '胀'), ('係', '系'), ('溫', '温'), ('黏', '黏'),
        ('門', '门'), ('檻', '槛'), ('訓', '训'), ('練', '练'), ('內', '内'),
        ('區', '区'), ('影', '影'), ('響', '响'), ('徵', '征'), ('篩', '筛'),
        ('選', '选'), ('僅', '仅'), ('邊', '边'), ('規', '规'), ('屆', '届'),
        ('複', '复'), ('請', '请'), ('範', '范'), ('圍', '围'), ('擊', '击'),
        ('動', '动'), ('條', '条'), ('坩', '坩'), ('堝', '埚'), ('試', '试'),
        ('噸', '吨'), ('補', '补'), ('償', '偿'), ('揮', '挥'), ('發', '发'),
        ('切', '切'), ('換', '换'), ('氣', '气'), ('體', '体'), ('減', '减'),
        ('無', '无'), ('鋁', '铝'), ('煅', '煅'), ('燒', '烧'), ('氫', '氢'),
        ('磷', '磷'), ('鍶', '锶'), ('碳', '碳'), ('鋇', '钡'), ('硫', '硫'),
        ('鎂', '镁'), ('菱', '菱'), ('礦', '矿'), ('輕', '轻'), ('鈣', '钙'),
        ('鈉', '钠'), ('純', '纯'), ('鹼', '碱'), ('劑', '剂'), ('錫', '锡'),
        ('鈰', '铈'), ('銻', '锑'), ('總', '总'), ('帶', '带'), ('強', '强'),
        ('組', '组'), ('達', '达'), ('狀', '状'), ('態', '态'), ('覽', '览'),
        ('詳', '详'), ('尋', '寻'), ('曲', '曲'), ('欄', '栏'), ('圖', '图'),
        ('藍', '蓝'), ('綠', '绿'), ('紅', '红'), ('證', '证'), ('刪', '删'),
        ('擷', '撷'), ('檔', '档'), ('寫', '写'), ('說', '说'),
        ('鋰', '锂'), ('輝', '辉'), ('嶺', '岭'), ('雲', '云'), ('雙', '双'),
        ('軌', '轨'), ('並', '并'), ('查', '查'), ('詢', '询'), ('過', '过'),
        ('濾', '滤'), ('協', '协'), ('核', '核'), ('駁', '驳'), ('撤', '撤'),
        ('銷', '销'), ('警', '警'), ('告', '告'), ('開', '开'), ('關', '关'),
        ('還', '还'), ('原', '原'), ('歷', '历'), ('史', '史'), ('運', '运'),
        ('佈', '布'), ('來', '来'), ('參', '参'), ('執', '执'), ('對', '对'), ('敗', '败'), ('時', '时'), ('會', '会'),
        ('業', '业'), ('樣', '样'), ('檢', '检'), ('滾', '滚'), ('為', '为'), ('矽', '硅'), ('筆', '笔'), ('紀', '纪'),
        ('經', '经'), ('繪', '绘'), ('聯', '联'), ('號', '号'), ('製', '制'), ('見', '见'), ('貼', '贴'), ('資', '资'),
        ('質', '质'), ('軸', '轴'), ('釔', '钇'), ('鈦', '钛'), ('鉀', '钾'), ('鉍', '铋'), ('銨', '铵'), ('鋅', '锌'),
        ('鋯', '锆'), ('錄', '录'), ('鐵', '铁'), ('鑭', '镧'), ('間', '间'), ('陣', '阵'), ('際', '际'), ('餘', '余'),
    ];

fn to_simplified(raw: &str) -> String {
    let mut phrased = raw.to_string();
    for &(tc, sc) in &[("支援", "支持")] {
        if phrased.contains(tc) {
            phrased = phrased.replace(tc, sc);
        }
    }
    phrased
        .chars()
        .map(|ch| TC_SC.iter().find(|&&(tc, _)| tc == ch).map_or(ch, |&(_, sc)| sc))
        .collect()
}

thread_local! {
    static L10N_CACHE: RefCell<HashMap<(u8, String), String>> = RefCell::new(HashMap::new());
}

/// Localizes a UI string written in Traditional Chinese into the active UI language. Strings
/// without CJK text (and zh-TW itself) pass through unchanged.
pub fn localize_ui_str(raw: &str) -> String {
    let mode = ACTIVE_UI_LANG.load(Ordering::Relaxed);
    if mode == 0 || !has_cjk(raw) {
        return raw.to_string();
    }
    L10N_CACHE.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(hit) = c.get(&(mode, raw.to_string())) {
            return hit.clone();
        }
        let out = match mode {
            1 => to_simplified(raw),
            2 => translate(raw, &phrase_table().en, true),
            _ => translate(raw, &phrase_table().ja, false),
        };
        if c.len() > 8192 {
            c.clear();
        }
        c.insert((mode, raw.to_string()), out.clone());
        out
    })
}
/// Engine warnings are English sentences with a fixed shape. (English, zh-TW, Japanese) fragments,
/// longest first; English is left untouched.
const WARNING_PHRASES: &[(&str, &str, &str)] = &[
    (
        "no cross-patent validation exists for this model (single source patent or in-sample fit); treat the value as indicative only.",
        "此模型沒有跨專利驗證（僅單一來源專利或樣本內擬合），數值僅供參考。",
        "このモデルには特許横断の検証がありません（単一特許またはサンプル内フィット）。値は参考程度に扱ってください。",
    ),
    (
        "the model barely beats the dataset mean for unseen patents, do not use it as a design constraint.",
        "對未見過的專利，模型幾乎不比資料平均值好，請勿作為設計限制。",
        "未知の特許に対してモデルはデータ平均とほぼ同程度です。設計制約には使わないでください。",
    ),
    ("physically inconsistent, the two models disagree.", "物理上不一致，兩個模型結果相左。", "物理的に矛盾しています。2つのモデルが食い違っています。"),
    ("is predicted below the strain point", "預測低於應變點", "の予測値がひずみ点を下回っています"),
    ("is predicted below the anneal point", "預測低於退火點", "の予測値が徐冷点を下回っています"),
    ("physically inconsistent.", "物理上不一致。", "物理的に矛盾しています。"),
    ("is outside the training range", "超出訓練範圍", "は学習範囲外です"),
    ("prediction is not finite.", "預測值不是有限數。", "予測値が有限ではありません。"),
    ("patent-grouped CV R²=", "專利分組 CV R²=", "特許分割 CV R²="),
    ("(extrapolation).", "（外推）。", "（外挿）。"),
    ("anneal point", "退火點", "徐冷点"),
    ("softening point", "軟化點", "軟化点"),
    ("predicted ", "預測值 ", "予測値 "),
    ("(<0.5);", "（<0.5）；", "（<0.5）；"),
];

/// Translates one engine warning into the active UI language (English passes through).
pub fn localize_warning(w: &str) -> String {
    let mode = ACTIVE_UI_LANG.load(Ordering::Relaxed);
    if mode == 2 {
        return w.to_string();
    }
    let mut s = w.to_string();
    for (en, zh, ja) in WARNING_PHRASES {
        if s.contains(en) {
            s = s.replace(en, if mode == 3 { ja } else { zh });
        }
    }
    if mode == 1 {
        s = to_simplified(&s);
    }
    s
}

/// Merges warnings that only differ in the property they name ("a: msg", "b: msg" -> "a, b: msg"),
/// so a model without validation produces one line instead of one per property.
pub fn group_warnings(ws: &[String]) -> Vec<String> {
    let mut order: Vec<String> = Vec::new();
    let mut map: HashMap<String, Vec<String>> = HashMap::new();
    for w in ws {
        let (prop, rest) = match w.split_once(": ") {
            Some((p, r)) if !p.contains(' ') => (p.to_string(), r.to_string()),
            _ => (String::new(), w.clone()),
        };
        if !map.contains_key(&rest) {
            order.push(rest.clone());
        }
        let props = map.entry(rest).or_default();
        if !prop.is_empty() {
            props.push(prop);
        }
    }
    order
        .into_iter()
        .map(|rest| match map.get(&rest) {
            Some(p) if !p.is_empty() => format!("{}: {rest}", p.join(", ")),
            _ => rest,
        })
        .collect()
}

pub fn label_div(text: impl Into<SharedString>) -> Div {
    let s: SharedString = text.into();
    div()
        .text_sm()
        .text_color(rgb(MUTED))
        .child(localize_ui_str(s.as_ref()))
}

pub fn small_label_div(text: impl Into<SharedString>) -> Div {
    let s: SharedString = text.into();
    div()
        .text_xs()
        .text_color(rgb(MUTED))
        .child(localize_ui_str(s.as_ref()))
}

pub fn chip_div(text: impl Into<SharedString>) -> Div {
    let s: SharedString = text.into();
    div()
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(rgb(TEAL_SOFT))
        .text_color(rgb(TEAL))
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .child(localize_ui_str(s.as_ref()))
}

pub fn badge_div(text: impl Into<SharedString>, bg_hex: u32, fg_hex: u32) -> Div {
    let s: SharedString = text.into();
    div()
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(rgb(bg_hex))
        .text_color(rgb(fg_hex))
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .child(localize_ui_str(s.as_ref()))
}

pub fn card_div() -> Div {
    div()
        .p_3()
        .rounded_md()
        .border_1()
        .border_color(rgb(LINE))
        .bg(rgb(SURFACE))
        .flex()
        .flex_col()
        .gap_2()
}

pub fn section_title_div(title: impl Into<SharedString>) -> Div {
    let s: SharedString = title.into();
    div()
        .text_lg()
        .text_color(rgb(INK))
        .font_weight(FontWeight::SEMIBOLD)
        .child(localize_ui_str(s.as_ref()))
}

pub fn sub_heading_div(title: impl Into<SharedString>) -> Div {
    let s: SharedString = title.into();
    div()
        .text_sm()
        .text_color(rgb(INK))
        .font_weight(FontWeight::SEMIBOLD)
        .child(localize_ui_str(s.as_ref()))
}
