use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    En,
    ZhTw,
    ZhCn,
    Ja,
}
impl Language {
    pub const ALL: [Self; 4] = [Self::En, Self::ZhTw, Self::ZhCn, Self::Ja];
    pub fn label(self) -> &'static str {
        match self {
            Self::En => "English",
            Self::ZhTw => "繁體中文",
            Self::ZhCn => "简体中文",
            Self::Ja => "日本語",
        }
    }
    pub fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::ZhTw => "zh-TW",
            Self::ZhCn => "zh-CN",
            Self::Ja => "ja",
        }
    }
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "en" => Some(Self::En),
            "zh-TW" => Some(Self::ZhTw),
            "zh-CN" => Some(Self::ZhCn),
            "ja" => Some(Self::Ja),
            _ => None,
        }
    }
    fn json(self) -> &'static str {
        match self {
            Self::En => include_str!("../locales/en.json"),
            Self::ZhTw => include_str!("../locales/zh-TW.json"),
            Self::ZhCn => include_str!("../locales/zh-CN.json"),
            Self::Ja => include_str!("../locales/ja.json"),
        }
    }
}
pub fn translations(language: Language) -> HashMap<String, String> {
    serde_json::from_str(language.json()).expect("valid locale")
}
pub fn tr<'a>(dict: &'a HashMap<String, String>, key: &'a str) -> &'a str {
    dict.get(key).map_or(key, String::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_locales_have_same_keys() {
        let base = translations(Language::En);
        for language in Language::ALL {
            let t = translations(language);
            assert_eq!(base.len(), t.len());
            assert_eq!(Language::from_code(language.code()), Some(language));
            for key in base.keys() {
                assert!(t.contains_key(key));
            }
        }
    }
}
