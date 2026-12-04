"""
vf_fusion/master_text.py
母版标准朗读文本库:
1. 规避读音歧义汉字词;
2. 区分「探针母版」(8-10s) 与「完整母版」(18-25s);
3. 提供 ja (主语言)、zh 与 en 对照文本;
4. 语言语速与预期时长校准公式接口。
"""

from typing import Dict, Any

PROBE_TEXTS: Dict[str, Dict[str, Any]] = {
    "ja": {
        "text": "木漏れ日が揺れる静かな午後、柔らかな風がおだやかに通りを吹き抜けていきます。",
        "char_count": 39,
        "expected_dur_s": 7.52,
        "max_new_tokens": 165,
    },
    "zh": {
        "text": "微风轻轻吹过树梢，温暖的阳光洒在安静的街道上，带来片刻的宁静。",
        "char_count": 31,
        "expected_dur_s": 7.32,
        "max_new_tokens": 160,
    },
    "en": {
        "text": "A gentle breeze whispers through the trees, while warm sunlight brightens the quiet street.",
        "word_count": 15,
        "expected_dur_s": 7.25,
        "max_new_tokens": 160,
    }
}

FULL_MASTER_TEXTS: Dict[str, Dict[str, Any]] = {
    "ja": {
        "text": "秋の澄んだ空の下、木々の葉が色鮮やかに揺れています。静かな午後の光が差し込む部屋で、温かいお茶を片手に本を開く時間は、心を穏やかに満たしてくれる大切なひとときです。",
        "char_count": 87,
        "expected_dur_s": 16.16,
        "max_new_tokens": 360,
    },
    "zh": {
        "text": "清晨的薄雾在微风中渐渐散去，阳光穿透薄云洒在大地上。沿着林间小道漫步，呼吸着清新湿润的空气，耳边伴随着清脆的鸟鸣，让人感受到大自然最纯粹的宁静与美好。",
        "char_count": 78,
        "expected_dur_s": 17.66,
        "max_new_tokens": 390,
    },
    "en": {
        "text": "The morning mist slowly fades away as gentle sunlight warms the quiet countryside. Walking along the peaceful path, surrounded by the soft rustle of leaves and cheerful birdsong, brings a deep sense of calm and clarity to the mind.",
        "word_count": 42,
        "expected_dur_s": 19.40,
        "max_new_tokens": 430,
    }
}


def estimate_expected_duration(text: str, lang: str = "ja") -> float:
    return estimate_expected_duration_and_guard(text, lang)["expected_duration_s"]


def calculate_max_new_tokens(text: str, lang: str = "ja", guard_ratio: float = 1.8, fps: float = 12.0) -> int:
    expected = estimate_expected_duration(text, lang)
    tokens = int(expected * guard_ratio * fps)
    return max(96, min(600, tokens))


def estimate_expected_duration_and_guard(text: str, lang: str = "ja") -> Dict[str, Any]:
    lang = lang.lower()
    if lang in ["ja", "japanese"]:
        count = len("".join(text.split()))
        expected = 0.5 + 0.18 * count
    elif lang in ["zh", "chinese"]:
        count = len("".join(text.split()))
        expected = 0.5 + 0.22 * count
    elif lang in ["en", "english"]:
        words = [w for w in text.strip().split() if w]
        count = len(words)
        expected = 0.5 + 0.45 * count
    else:
        count = len(text)
        expected = 0.5 + 0.20 * count

    max_tokens = int(expected * 1.8 * 12)
    max_tokens = max(96, min(600, max_tokens))

    return {
        "lang": lang,
        "unit_count": count,
        "expected_duration_s": round(expected, 2),
        "max_new_tokens": max_tokens,
    }



def get_probe_text(lang: str = "ja") -> str:
    """获取指定语言的标准短句母版文本字符串"""
    item = PROBE_TEXTS.get(lang.lower(), PROBE_TEXTS["ja"])
    return item["text"] if isinstance(item, dict) else str(item)


def get_full_master_text(lang: str = "ja") -> str:
    """获取指定语言的标准长句母版文本字符串"""
    item = FULL_MASTER_TEXTS.get(lang.lower(), FULL_MASTER_TEXTS["ja"])
    return item["text"] if isinstance(item, dict) else str(item)

