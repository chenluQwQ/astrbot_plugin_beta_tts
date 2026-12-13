from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from astrbot.api import logger
from astrbot.core.utils.astrbot_path import get_astrbot_temp_path

# MiniMax 官方 T2A V2 全量情绪说明（不同模型系列支持子集不同）
MINIMAX_EMOTIONS: dict[str, str] = {
    "auto": "默认首选，日常对话、平淡陈述、不确定情绪或混合情绪时使用",
    "whisper": "亲密对话、耳语、气声、低语、贴近耳朵说悄悄话（仅 speech-2.6 支持）",
    "happy": "开心、高兴、喜悦、撒娇、兴奋、轻快愉悦",
    "sad": "悲伤、难过、委屈、低落、失落",
    "angry": "生气、愤怒、恼怒、不满、训斥",
    "calm": "平静、冷静、中性自然、温柔安抚、淡定",
    "fluent": "流畅、生动、自然口语化闲聊（仅 speech-2.6 支持）",
    "surprised": "惊讶、吃惊、震惊",
    "fearful": "恐惧、害怕、紧张、慌张",
    "disgusted": "厌恶、嫌弃、反感",
}

# Speech-2.8 / 02 / 01 通用的 7 种基础情绪 + auto（不支持 whisper / fluent）
MINIMAX_BASE_EMOTIONS: dict[str, str] = {
    k: v for k, v in MINIMAX_EMOTIONS.items() if k not in ("whisper", "fluent")
}

MINIMAX_SOUND_EFFECTS_DESC: dict[str, str] = {
    "none": "无音效（日常对话默认选此项）",
    "lofi_telephone": "电话音 / 语音通话 / 对讲机",
    "spacious_echo": "空旷房间回声 / 空间回声",
    "auditorium_echo": "大礼堂混响 / 大厅回声",
    "robotic": "机械音 / 机器人",
}

MINIMAX_SOUND_EFFECTS: set[str] = set(MINIMAX_SOUND_EFFECTS_DESC.keys())

MINIMAX_LANGUAGES: dict[str, str] = {
    "auto": "混合语言（如中英夹杂含英文单词/缩写、中日混杂等）或无法确定时一律选此项",
    "Chinese": "纯中文 / 普通话",
    "Chinese,Yue": "粤语 / 广东话（对话为粤语或用户明确要求用粤语输出）",
    "English": "纯英文 / 英语",
    "Japanese": "纯日文 / 日语",
    "Korean": "纯韩文 / 韩语",
}

# 朗读语言别名（中文名 / 缩写 → MiniMax language_boost 标准名）
_LANGUAGE_ALIASES: dict[str, str] = {
    "中文": "Chinese", "普通话": "Chinese", "汉语": "Chinese", "zh": "Chinese",
    "zh-cn": "Chinese", "mandarin": "Chinese",
    "粤语": "Chinese,Yue", "广东话": "Chinese,Yue", "yue": "Chinese,Yue",
    "cantonese": "Chinese,Yue", "chinese,yue": "Chinese,Yue",
    "英语": "English", "英文": "English", "en": "English", "eng": "English",
    "日语": "Japanese", "日文": "Japanese", "ja": "Japanese", "jp": "Japanese",
    "韩语": "Korean", "韩文": "Korean", "ko": "Korean", "kr": "Korean",
    "法语": "French", "法文": "French", "fr": "French",
    "德语": "German", "德文": "German", "de": "German",
    "西班牙语": "Spanish", "西语": "Spanish", "es": "Spanish",
    "俄语": "Russian", "俄文": "Russian", "ru": "Russian",
    "意大利语": "Italian", "it": "Italian",
    "葡萄牙语": "Portuguese", "pt": "Portuguese",
    "阿拉伯语": "Arabic", "ar": "Arabic",
    "泰语": "Thai", "th": "Thai",
    "越南语": "Vietnamese", "vi": "Vietnamese",
    "印尼语": "Indonesian", "id": "Indonesian",
}

# 表示“保持原文语言、不翻译”的输入
_KEEP_ORIGINAL_WORDS: frozenset[str] = frozenset(
    {"", "auto", "off", "none", "original", "原文", "关闭", "不翻译"}
)


def resolve_tts_language(name: str) -> str:
    """把用户填写的朗读语言解析为 MiniMax language_boost 标准名。

    返回空字符串表示保持原文语言（不翻译）。未收录的语言名首字母大写后原样返回。
    """
    raw = str(name or "").strip()
    low = raw.lower()
    if low in _KEEP_ORIGINAL_WORDS:
        return ""
    if low in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[low]
    if raw in _LANGUAGE_ALIASES:
        return _LANGUAGE_ALIASES[raw]
    return raw[:1].upper() + raw[1:]


MINIMAX_NUMERIC_PARAMS: list[dict[str, Any]] = [
    {
        "name": "speed",
        "range": "0.5~2.0",
        "default": 1.0,
        "desc": "语速；尽量不要调整，一律保持默认 1.0，仅在用户明确要求加快或放慢语速时才微调",
    },
    {
        "name": "vol",
        "range": "0.0~10.0（>0）",
        "default": 1.0,
        "desc": "音量；固定保持默认值 1.0",
    },
    {
        "name": "pitch",
        "range": "-12~12（整数）",
        "default": 0,
        "desc": "音高/语调；严禁修改，固定为 0",
    },
    {
        "name": "modify_pitch",
        "range": "-100~100（整数）",
        "default": 0,
        "desc": "声音修饰音高；严禁修改，固定为 0",
    },
    {
        "name": "intensity",
        "range": "-100~100（整数）",
        "default": 0,
        "desc": "声音修饰强度；严禁修改，固定为 0",
    },
    {
        "name": "timbre",
        "range": "-100~100（整数）",
        "default": 0,
        "desc": "音色微调；严禁修改，固定为 0",
    },
]

# Speech-2.8 原生 19 组语气词（MiniMax 引擎实际仅识别半角英文标签）
_ZH_TO_EN_INTERJECTIONS: dict[str, str] = {
    "笑声": "laughs",
    "轻笑": "chuckle",
    "咳嗽": "coughs",
    "清嗓子": "clear-throat",
    "呻吟": "groans",
    "正常换气": "breath",
    "喘气": "pant",
    "吸气": "inhale",
    "呼气": "exhale",
    "倒吸气": "gasps",
    "吸鼻子": "sniffs",
    "叹气": "sighs",
    "喷鼻息": "snorts",
    "打嗝": "burps",
    "咂嘴": "lip-smacking",
    "哼唱": "humming",
    "嘶嘶声": "hissing",
    "嗯": "emm",
    "喷嚏": "sneezes",
}

MINIMAX_EN_INTERJECTION_DESC: dict[str, str] = {
    "chuckle": "轻笑、笑了笑、微微笑意",
    "laughs": "开心大笑",
    "humming": "心情很好哼唱",
    "sighs": "叹气、叹了口气、无奈或松一口气",
    "groans": "撒娇抱怨或疲惫呻吟",
    "sniffs": "委屈吸鼻子、抽泣",
    "snorts": "傲娇轻哼、喷鼻息",
    "breath": "长句间自然换气",
    "inhale": "吸气",
    "exhale": "呼气",
    "pant": "跑动喘气",
    "gasps": "震惊倒吸气",
    "emm": "思考犹豫嗯",
    "clear-throat": "清嗓子准备开口",
    "coughs": "咳嗽",
    "lip-smacking": "嘴馋咂嘴",
    "sneezes": "打喷嚏",
    "burps": "打嗝",
    "hissing": "嘶嘶声",
}

# 常见括号动作/拟声词到原生语气词的兜底映射（用于小模型漏转或未启用小模型时）
_ZH_INTERJECTION_ALIASES: dict[str, str] = {
    **_ZH_TO_EN_INTERJECTIONS,
    "笑": "chuckle",
    "微笑": "chuckle",
    "偷笑": "chuckle",
    "噗嗤": "chuckle",
    "嘻嘻": "chuckle",
    "呵呵": "chuckle",
    "大笑": "laughs",
    "哈哈": "laughs",
    "哈哈哈": "laughs",
    "叹了口气": "sighs",
    "叹口气": "sighs",
    "唉": "sighs",
    "咳": "coughs",
    "咳咳": "coughs",
    "咳嗽声": "coughs",
    "深呼吸": "breath",
    "深吸一口气": "inhale",
    "倒吸一口凉气": "gasps",
    "倒吸一口气": "gasps",
    "抽泣": "sniffs",
    "哼": "snorts",
    "嗯哼": "emm",
    "阿嚏": "sneezes",
}

_VALID_EN_INTERJECTIONS: frozenset[str] = frozenset(_ZH_TO_EN_INTERJECTIONS.values())
_ZH_INTERJECTION_RE = re.compile(
    r"[（(]\s*("
    + "|".join(re.escape(k) for k in sorted(_ZH_INTERJECTION_ALIASES, key=len, reverse=True))
    + r")\s*[）)]"
)
_EN_FULLWIDTH_INTERJECTION_RE = re.compile(
    r"[（(]\s*("
    + "|".join(re.escape(v) for v in sorted(_VALID_EN_INTERJECTIONS, key=len, reverse=True))
    + r")\s*[）)]",
    re.IGNORECASE,
)
_INTERJECTION_TERMS = (*_VALID_EN_INTERJECTIONS, *_ZH_INTERJECTION_ALIASES.keys())
INTERJECTION_TAG_RE = re.compile(
    r"[（(]\s*(?:"
    + "|".join(re.escape(t) for t in sorted(_INTERJECTION_TERMS, key=len, reverse=True))
    + r")\s*[）)]",
    re.IGNORECASE,
)
_PAREN_BLOCK_RE = re.compile(r"[（(][^（()）]*[）)]")
PAUSE_TAG_RE = re.compile(r"<#\s*\d+(?:\.\d+)?\s*#>")


@dataclass(frozen=True)
class PlatformPromptSpec:
    """TTS 平台能力与提示词参数规范（便于后续扩展其他 TTS 平台）。"""

    platform_id: str
    display_name: str
    languages: dict[str, str] = field(default_factory=dict)
    language_extra_note: str = ""
    emotions: dict[str, str] = field(default_factory=dict)
    sound_effects: dict[str, str] = field(default_factory=dict)
    numeric_params: list[dict[str, Any]] = field(default_factory=list)
    supports_interjections: bool = False
    interjections: dict[str, str] = field(default_factory=dict)
    supports_pauses: bool = False
    pause_example: str = "<#0.5#>"
    pause_range_desc: str = "0.01~99.99 秒，日常对话推荐 0.3~1.0"
    unsupported_languages: frozenset[str] = field(default_factory=frozenset)
    output_template: dict[str, Any] = field(default_factory=dict)


MINIMAX_OUTPUT_TEMPLATE: dict[str, Any] = {
    "can_speak": True,
    "language_boost": "auto",
    "emotion": "auto",
    "sound_effects": "none",
    "speed": 1.0,
    "pitch": 0,
    "vol": 1.0,
    "modify_pitch": 0,
    "intensity": 0,
    "timbre": 0,
    "text": "处理后的朗读台词",
}

def _build_minimax_spec(
    *,
    platform_id: str,
    display_name: str,
    emotions: dict[str, str],
    supports_interjections: bool,
    unsupported_languages: frozenset[str] = frozenset(),
) -> PlatformPromptSpec:
    """构建各代 MiniMax 模型的平台提示词规范。"""
    lang_note = '若为其他单一语种（如 French、German、Spanish、Russian 等），可填对应标准英文语种名；无法确定时填 "auto"。'
    if unsupported_languages:
        blocked = "、".join(sorted(w.capitalize() for w in unsupported_languages))
        lang_note += f' 注意：当前模型不支持 {blocked}，遇到这些语种时填 "auto"。'
    return PlatformPromptSpec(
        platform_id=platform_id,
        display_name=display_name,
        languages=MINIMAX_LANGUAGES,
        language_extra_note=lang_note,
        emotions=emotions,
        sound_effects=MINIMAX_SOUND_EFFECTS_DESC,
        numeric_params=MINIMAX_NUMERIC_PARAMS,
        supports_interjections=supports_interjections,
        interjections=MINIMAX_EN_INTERJECTION_DESC if supports_interjections else {},
        supports_pauses=True,
        pause_example="<#0.5#>",
        pause_range_desc="0.01~99.99 秒，日常对话推荐 0.3~1.0",
        unsupported_languages=unsupported_languages,
        output_template=MINIMAX_OUTPUT_TEMPLATE,
    )


MINIMAX_SPEECH_28_SPEC = _build_minimax_spec(
    platform_id="minimax_speech_28",
    display_name="MiniMax Speech-2.8",
    emotions=MINIMAX_BASE_EMOTIONS,
    supports_interjections=True,
)

MINIMAX_SPEECH_26_SPEC = _build_minimax_spec(
    platform_id="minimax_speech_26",
    display_name="MiniMax Speech-2.6",
    emotions=MINIMAX_EMOTIONS,
    supports_interjections=False,
)

_LEGACY_UNSUPPORTED_LANGS = frozenset({"persian", "filipino", "tamil"})

MINIMAX_SPEECH_02_SPEC = _build_minimax_spec(
    platform_id="minimax_speech_02",
    display_name="MiniMax Speech-02",
    emotions=MINIMAX_BASE_EMOTIONS,
    supports_interjections=False,
    unsupported_languages=_LEGACY_UNSUPPORTED_LANGS,
)

MINIMAX_SPEECH_01_SPEC = _build_minimax_spec(
    platform_id="minimax_speech_01",
    display_name="MiniMax Speech-01",
    emotions=MINIMAX_BASE_EMOTIONS,
    supports_interjections=False,
    unsupported_languages=_LEGACY_UNSUPPORTED_LANGS,
)

_MINIMAX_FAMILY_SPECS: dict[str, PlatformPromptSpec] = {
    "2.8": MINIMAX_SPEECH_28_SPEC,
    "2.6": MINIMAX_SPEECH_26_SPEC,
    "02": MINIMAX_SPEECH_02_SPEC,
    "01": MINIMAX_SPEECH_01_SPEC,
}


def resolve_minimax_family(model_name: str) -> str:
    """从模型名中识别 MiniMax 模型系列（2.8 / 2.6 / 02 / 01），默认 2.8。"""
    low = str(model_name or "").lower()
    for family in ("2.8", "2.6", "02", "01"):
        if family in low:
            return family
    return "2.8"


def get_minimax_spec(
    *,
    model_name: str = "",
    is_28: bool | None = None,
) -> PlatformPromptSpec:
    """根据模型名称（或兼容的 is_28 标志）返回对应的 MiniMax 平台规范。"""
    if model_name:
        return _MINIMAX_FAMILY_SPECS[resolve_minimax_family(model_name)]
    if is_28 is not None:
        return MINIMAX_SPEECH_28_SPEC if is_28 else MINIMAX_SPEECH_26_SPEC
    return MINIMAX_SPEECH_28_SPEC


def sanitize_text_for_spec(
    text: str,
    spec: PlatformPromptSpec,
    *,
    allow_interjections: bool,
    allow_pauses: bool,
) -> str:
    """按开关与平台规范兜底清理括号动作描写、语气词标签与停顿标记。"""
    use_interjections = allow_interjections and spec.supports_interjections

    if use_interjections:
        text = _ZH_INTERJECTION_RE.sub(
            lambda m: f"({_ZH_INTERJECTION_ALIASES[m.group(1)]})", text
        )
        text = _EN_FULLWIDTH_INTERJECTION_RE.sub(
            lambda m: f"({m.group(1).lower()})", text
        )

    def _replace_paren(m: re.Match[str]) -> str:
        inner = m.group(0)[1:-1].strip().lower()
        if use_interjections and inner in _VALID_EN_INTERJECTIONS:
            return f"({inner})"
        return ""

    for _ in range(5):
        new_text = _PAREN_BLOCK_RE.sub(_replace_paren, text)
        if new_text == text:
            break
        text = new_text

    if not (allow_pauses and spec.supports_pauses):
        text = PAUSE_TAG_RE.sub("", text)

    return re.sub(r"\s+", " ", text).strip()


def _extract_http_error_detail(resp: httpx.Response) -> str:
    """从非 2xx HTTP 响应中提取可读的错误详情。"""
    detail = ""
    try:
        data = resp.json()
        if isinstance(data, dict):
            parts = []
            for key in ("status_code", "error", "status_msg", "message", "detail"):
                val = data.get(key)
                if val is not None and str(val).strip():
                    parts.append(f"{key}={val}")
            detail = ", ".join(parts) if parts else str(data)
    except ValueError:
        pass
    if not detail:
        detail = (resp.text or "").strip()
    if len(detail) > 500:
        detail = detail[:500] + "..."
    return detail or resp.reason_phrase or "未知错误"


async def call_minimax_adapter(
    *,
    http_client: httpx.AsyncClient | None,
    tts_provider: Any,
    text: str,
    emotion: str,
    sound_effect: str,
    prosody: dict[str, Any],
    allow_prosody_control: bool,
    debug_mode: bool = False,
) -> str:
    """调用 OpenAI TTS 兼容的 minimaxTTS-openai-adapter 合成音频文件。"""
    p_cfg = getattr(tts_provider, "provider_config", {}) or {}
    api_base = str(
        p_cfg.get("api_base") or "https://api.openai.com/v1"
    ).rstrip("/")
    endpoint = api_base if api_base.endswith("/audio/speech") else f"{api_base}/audio/speech"

    api_key = str(
        getattr(tts_provider, "chosen_api_key", "") or p_cfg.get("api_key", "")
    )
    model = str(
        (tts_provider.get_model() if hasattr(tts_provider, "get_model") else "")
        or p_cfg.get("model", "")
        or "speech-2.8-hd"
    )
    voice = str(
        getattr(tts_provider, "voice", "") or p_cfg.get("openai-tts-voice", "alloy")
    )

    spec = get_minimax_spec(model_name=model)
    payload: dict[str, Any] = {
        "model": model,
        "voice": voice,
        "input": text,
        "response_format": "wav",
    }
    if emotion and emotion in MINIMAX_EMOTIONS and emotion != "auto":
        if emotion in spec.emotions:
            payload["emotion"] = emotion
        elif emotion == "whisper":
            # 非 2.6 模型不支持 whisper，安全降级为 calm
            payload["emotion"] = "calm"
    if (
        sound_effect
        and sound_effect in MINIMAX_SOUND_EFFECTS
        and sound_effect != "none"
    ):
        payload["sound_effects"] = sound_effect

    lang = str(prosody.get("language_boost") or "").strip()
    if lang and lang.lower() != "auto":
        if lang.lower() in spec.unsupported_languages:
            payload["language_boost"] = "auto"
        else:
            payload["language_boost"] = lang

    if allow_prosody_control:
        speed = prosody.get("speed")
        if isinstance(speed, (int, float)) and 0.5 <= float(speed) <= 2.0 and float(speed) != 1.0:
            payload["speed"] = float(speed)

        pitch = prosody.get("pitch")
        if isinstance(pitch, (int, float)) and -12 <= int(pitch) <= 12 and int(pitch) != 0:
            payload["pitch"] = int(pitch)

        vol = prosody.get("vol")
        if isinstance(vol, (int, float)) and 0.0 < float(vol) <= 10.0 and float(vol) != 1.0:
            payload["vol"] = float(vol)

        for mod_key in ("modify_pitch", "intensity", "timbre"):
            m_val = prosody.get(mod_key)
            if (
                isinstance(m_val, (int, float))
                and -100 <= int(m_val) <= 100
                and int(m_val) != 0
            ):
                payload[mod_key] = int(m_val)

    if debug_mode:
        logger.info(
            f"[BetaTTS] 请求中转服务 {endpoint} | lang={payload.get('language_boost', 'auto')}, "
            f"emotion={payload.get('emotion', 'auto')}, sfx={payload.get('sound_effects', 'none')}"
        )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if http_client is not None:
        resp = await http_client.post(endpoint, headers=headers, json=payload)
    else:
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            resp = await client.post(endpoint, headers=headers, json=payload)
    if resp.is_error:
        detail = _extract_http_error_detail(resp)
        raise httpx.HTTPStatusError(
            f"HTTP {resp.status_code} ({endpoint}): {detail}",
            request=resp.request,
            response=resp,
        )
    if not resp.content:
        raise RuntimeError("MiniMax 中转返回空音频数据")

    content_type = resp.headers.get("content-type", "").lower()
    ext = "mp3" if "mpeg" in content_type or "mp3" in content_type else "wav"
    temp_dir = Path(get_astrbot_temp_path())
    temp_dir.mkdir(parents=True, exist_ok=True)
    out_path = temp_dir / f"beta_tts_{uuid.uuid4().hex[:12]}.{ext}"
    out_path.write_bytes(resp.content)
    return str(out_path)
