from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any

import httpx

from astrbot.api import AstrBotConfig, llm_tool, logger
from astrbot.api.event import AstrMessageEvent, MessageChain, ResultContentType, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register
from astrbot.core import file_token_service
from astrbot.core.message.components import Plain, Record

from .adapters import (
    call_minimax_adapter,
    get_minimax_spec,
    resolve_tts_language,
    sanitize_text_for_spec,
)
from .prompts import build_optimizer_prompts

PLUGIN_VERSION = "1.1.0"


@register(
    "beta_tts",
    "柯尔",
    "小贝的智能语音优化（MiniMax专用）- 结合小模型决策与语音优化的智能 TTS 策略插件",
    PLUGIN_VERSION,
)
class BetaTTSPlugin(Star):
    """接管 AstrBot 语音发送策略（MiniMax 中转专用）。"""

    def __init__(self, context: Context, config: AstrBotConfig | None = None):
        super().__init__(context)
        self.config: AstrBotConfig | dict[str, Any] = (
            config if config is not None else {}
        )
        self._http_client: httpx.AsyncClient | None = None

    async def initialize(self) -> None:
        self._http_client = httpx.AsyncClient(timeout=60.0, follow_redirects=True)
        self._sync_profile_probabilities()
        logger.info(f"[BetaTTS] 小贝的智能语音优化（MiniMax专用）v{PLUGIN_VERSION} 已启动")

    @filter.on_astrbot_loaded()
    async def on_astrbot_loaded(self) -> None:
        self._sync_profile_probabilities()

    async def terminate(self) -> None:
        if self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    # =========================================================================
    # 配置与分组概率管理
    # =========================================================================

    def _cfg(self, section: str, key: str, default: Any = None) -> Any:
        sec = self.config.get(section, {})
        if isinstance(sec, dict):
            return sec.get(key, default)
        return default

    def _is_debug(self) -> bool:
        return bool(self.config.get("debug_mode", False))

    def _is_prompt_log_enabled(self) -> bool:
        return bool(self.config.get("log_prompt_detail", False))

    def _get_all_astrbot_profiles(self) -> list[tuple[str, str, float | None]]:
        """返回 AstrBot 当前所有配置分组 [(id, name, native_tts_prob), ...]。"""
        profiles: list[tuple[str, str, float | None]] = []
        try:
            acm = self.context.astrbot_config_mgr
            confs = getattr(acm, "confs", {}) or {}
            abconf_data = getattr(acm, "abconf_data", None) or {}

            def _read_native_prob(cid: str) -> float | None:
                conf_obj = confs.get(cid)
                if conf_obj is None:
                    return None
                tts_cfg = conf_obj.get("provider_tts_settings", {})
                if isinstance(tts_cfg, dict) and "trigger_probability" in tts_cfg:
                    try:
                        return max(0.0, min(1.0, float(tts_cfg["trigger_probability"])))
                    except (TypeError, ValueError):
                        return None
                return None

            profiles.append(("default", "default", _read_native_prob("default")))
            for conf_id, meta in abconf_data.items():
                if isinstance(meta, dict):
                    name = str(meta.get("name") or conf_id).strip()
                    profiles.append((str(conf_id), name, _read_native_prob(str(conf_id))))
        except Exception as e:
            if self._is_debug():
                logger.warning(f"[BetaTTS] 读取 AstrBot 配置分组失败: {e}")
        return profiles or [("default", "default", None)]

    def _parse_profile_probabilities(self) -> dict[str, float]:
        """解析插件配置中的分组概率列表。"""
        raw_list = self._cfg("trigger_settings", "profile_probabilities", []) or []
        mapping: dict[str, float] = {}
        for item in raw_list:
            if not isinstance(item, str) or "|" not in item:
                continue
            name, raw_prob = item.split("|", 1)
            name = name.strip()
            if not name:
                continue
            try:
                prob = max(0.0, min(1.0, float(raw_prob.strip())))
                mapping[name] = prob
            except ValueError:
                continue
        return mapping

    def _sync_profile_probabilities(self, *, force_from_native: bool = False) -> int:
        """将 AstrBot 现有配置分组及其原生 TTS 概率同步到插件配置列表。"""
        trig = self.config.get("trigger_settings")
        if not isinstance(trig, dict):
            return 0
        existing = self._parse_profile_probabilities()
        default_prob = max(
            0.0, min(1.0, float(trig.get("default_probability", 0.3)))
        )

        changed = False
        synced_count = 0
        raw_list = [] if force_from_native else list(trig.get("profile_probabilities") or [])
        if force_from_native:
            existing.clear()
            changed = True

        for conf_id, conf_name, native_prob in self._get_all_astrbot_profiles():
            target_prob = native_prob if native_prob is not None else default_prob
            if conf_name not in existing and conf_id not in existing:
                raw_list.append(f"{conf_name}|{target_prob}")
                existing[conf_name] = target_prob
                changed = True
                synced_count += 1

        if changed:
            trig["profile_probabilities"] = raw_list
            if isinstance(self.config, AstrBotConfig):
                try:
                    self.config.save_config()
                    logger.info("[BetaTTS] 已同步 AstrBot 配置分组及原生概率到插件设置")
                except Exception as e:
                    logger.warning(f"[BetaTTS] 保存同步后的分组概率失败: {e}")
        return synced_count

    def _get_profile_probability(self, umo: str) -> tuple[str, float]:
        """根据 UMO 解析命中的 AstrBot 分组及对应触发概率。"""
        default_prob = max(
            0.0,
            min(1.0, float(self._cfg("trigger_settings", "default_probability", 0.3))),
        )
        mapping = self._parse_profile_probabilities()
        try:
            info = self.context.astrbot_config_mgr.get_conf_info(umo)
            conf_id = str(info.get("id", "default"))
            conf_name = str(info.get("name", conf_id))
        except Exception:
            conf_id, conf_name = "default", "default"

        if conf_name in mapping:
            return conf_name, mapping[conf_name]
        if conf_id in mapping:
            return conf_name, mapping[conf_id]
        return conf_name, default_prob

    # =========================================================================
    # LLM 主动请求接口：工具 + 提示词注入
    # =========================================================================

    @llm_tool(name="request_voice_reply")
    async def request_voice_reply(self, event: AstrMessageEvent, language: str = "") -> str:
        """当你希望本轮回复使用语音发送给用户时调用此工具。不要与 [voice] 标记同时使用。

        Args:
            language(string): 可选。用户要求用某种语言说时填写，如 English、Japanese、粤语；语音会翻译成该语言朗读，文字回复照常用原来的语言写。没有要求就留空。
        """
        event.set_extra("_beta_tts_tool_requested", True)
        target = resolve_tts_language(language)
        if target:
            event.set_extra("_beta_tts_language", target)
            return (
                f"已标记本轮回复使用语音发送，语音会翻译成 {target} 朗读。"
                "请直接正常回复用户，不用自己翻译，也无需再添加 [voice] 标记。"
            )
        return "已标记本轮回复使用语音发送，请直接正常回复用户，无需再添加 [voice] 标记。"

    @filter.on_llm_request()
    async def on_llm_request(
        self, event: AstrMessageEvent, req: ProviderRequest
    ) -> None:
        if not self.config.get("enabled", True):
            return

        self._hook_segmented_stream(event)

        # 若关闭工具开关，则从本次请求工具集中移除 request_voice_reply
        if not self._cfg("trigger_settings", "enable_llm_tool", True) and req.func_tool:
            try:
                req.func_tool.remove_tool("request_voice_reply")
            except Exception:
                pass

        # 注入 [voice] 提示词
        if self._cfg("trigger_settings", "enable_voice_tag", True) and self._cfg(
            "trigger_settings", "inject_voice_prompt", True
        ):
            prompt_text = str(
                self._cfg("trigger_settings", "voice_prompt_text", "") or ""
            ).strip()
            if prompt_text and prompt_text not in (req.system_prompt or ""):
                req.system_prompt = (
                    f"{req.system_prompt}\n\n{prompt_text}"
                    if req.system_prompt
                    else prompt_text
                )

    # =========================================================================
    # 核心消息处理流水线（第 1~4 步）
    # =========================================================================

    @filter.on_decorating_result()
    async def on_decorating_result(self, event: AstrMessageEvent) -> None:
        if not self.config.get("enabled", True):
            return

        result = event.get_result()
        # 流式输出时文字已逐段发出，这里收到的是汇总后的全文
        is_stream = (
            result is not None
            and result.result_content_type == ResultContentType.STREAMING_FINISH
        )
        if not result or not result.chain or not (result.is_llm_result() or is_stream):
            return
        if is_stream and event.get_extra("_beta_tts_segmented", False):
            # 已在流式分段时逐句发过语音
            return

        plain_comps = [c for c in result.chain if isinstance(c, Plain)]
        if not plain_comps:
            return

        raw_text = "\n".join(c.text for c in plain_comps if c.text).strip()
        if not raw_text:
            return

        # 步骤 1：剥离 [voice] 占位符，并合并工具标记（幂等去重）
        enable_tag = bool(self._cfg("trigger_settings", "enable_voice_tag", True))
        voice_tag = str(self._cfg("trigger_settings", "voice_tag", "[voice]") or "[voice]")
        cleaned_text, has_voice_tag = self._strip_voice_tag(
            raw_text, voice_tag if enable_tag else ""
        )
        if has_voice_tag:
            self._update_plain_text_in_chain(result.chain, voice_tag)

        if not cleaned_text:
            return

        has_tool_flag = bool(event.get_extra("_beta_tts_tool_requested", False))
        force_tts = has_voice_tag or has_tool_flag

        if not force_tts:
            profile_name, prob = self._get_profile_probability(event.unified_msg_origin)
            roll = random.random()
            if self._is_debug():
                logger.info(
                    f"[BetaTTS] 分组 '{profile_name}' 概率={prob:.2f}, roll={roll:.3f}"
                )
            if roll > prob:
                return
        elif self._is_debug():
            logger.info(
                f"[BetaTTS] AI 主动触发语音 (tag={has_voice_tag}, tool={has_tool_flag})"
            )

        # 获取 TTS Provider（优先插件指定，其次会话当前）
        tts_provider = await self._resolve_tts_provider(event.unified_msg_origin)
        if tts_provider is None:
            logger.warning("[BetaTTS] 未找到可用的 TTS Provider，跳过语音合成")
            return

        # 步骤 2：字数硬上限拦截（超过 500 中文字默认拦下）
        max_len = int(self._cfg("llm_optimizer_settings", "max_tts_length", 500) or 0)
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", cleaned_text))
        if max_len > 0 and (cjk_count > max_len or len(cleaned_text) > max_len * 2):
            if self._is_debug():
                logger.info(
                    f"[BetaTTS] 文本中文字数 {cjk_count}（总长 {len(cleaned_text)}）超过上限 {max_len}，默认拦下不朗读"
                )
            return

        # 非流式且 AstrBot 开启了分段回复：按同样的规则切段，每段一条语音
        if not is_stream:
            segments = self._split_like_astrbot(event, cleaned_text)
            if len(segments) > 1:
                await self._send_segmented_voice(event, result, segments, tts_provider)
                return

        # 步骤 3：小模型一次性完成“是否适合朗读 + 口语化优化 + 语气/情绪/停顿标注”
        speak_text = cleaned_text
        emotion = "auto"
        sound_effect = "none"
        prosody: dict[str, Any] = {}

        target_language = self._get_target_language(event)
        opt = await self._run_llm_optimizer(
            event,
            cleaned_text,
            tts_provider,
            force_tts=force_tts,
            target_language=target_language,
        )
        if opt is None and target_language:
            logger.warning(f"[BetaTTS] 小模型未返回结果，无法翻译成 {target_language}，朗读原文")
        if opt is not None:
            if opt.get("can_speak") in (False, "false", "False"):
                if self._is_debug():
                    logger.info("[BetaTTS] 小模型判定本条内容不适合朗读，仅发送文字")
                return
            speak_text = opt.get("text") or cleaned_text
            emotion = opt.get("emotion") or "auto"
            sound_effect = opt.get("sound_effects") or "none"
            prosody = dict(opt)
            if target_language:
                # 朗读语言已确定时不采用小模型自选的 language_boost
                prosody["language_boost"] = target_language
        elif "```" in cleaned_text:
            if self._is_debug():
                logger.info("[BetaTTS] 小模型未返回结果且正文含代码块，跳过朗读")
            return

        speak_text = self._sanitize_by_switches(
            speak_text,
            model_name=self._resolve_minimax_model_name(tts_provider),
        )
        if not speak_text.strip():
            return

        # 步骤 4：发送给 MiniMax 中转服务并组装 Record
        try:
            audio_path = await self._synthesize_audio(
                tts_provider=tts_provider,
                text=speak_text,
                emotion=emotion,
                sound_effect=sound_effect,
                prosody=prosody,
            )
        except Exception as e:
            logger.error(f"[BetaTTS] 语音合成失败，回退为文本发送: {e}", exc_info=True)
            return

        if not audio_path:
            return

        record_comp = await self._build_record_component(audio_path, speak_text)
        if is_stream:
            # 流式结束的结果不会再被发送，语音单独补发一条
            await event.send(MessageChain(chain=[record_comp]))
            return
        dual_output = bool(self._cfg("trigger_settings", "dual_output", False))

        new_chain = []
        inserted_record = False
        for comp in result.chain:
            if isinstance(comp, Plain):
                if not inserted_record:
                    new_chain.append(record_comp)
                    inserted_record = True
                if dual_output and comp.text.strip():
                    new_chain.append(comp)
            else:
                new_chain.append(comp)

        result.chain = new_chain

    # =========================================================================
    # 辅助方法：标记清理、Jev、小模型、MiniMax 中转调用
    # =========================================================================

    @staticmethod
    def _strip_voice_tag(text: str, tag: str) -> tuple[str, bool]:
        if not tag or tag not in text:
            return text.strip(), False
        return BetaTTSPlugin._remove_tag(text, tag), True

    @staticmethod
    def _remove_tag(text: str, tag: str) -> str:
        """去掉标记及其两侧的空格，保留换行（分段回复常按空行切段）。"""
        text = re.sub(rf"[ \t]*{re.escape(tag)}[ \t]*", " ", text)
        text = re.sub(r"[ \t]+(?=\n)|(?<=\n)[ \t]+", "", text)
        return text.strip()

    @staticmethod
    def _update_plain_text_in_chain(chain: list, tag: str) -> None:
        if not tag:
            return
        for comp in chain:
            if isinstance(comp, Plain) and tag in comp.text:
                comp.text = BetaTTSPlugin._remove_tag(comp.text, tag)

    @staticmethod
    def _extract_msg_text(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = str(part.get("text", "")).strip()
                    if txt:
                        parts.append(txt)
            return " ".join(parts).strip()
        return ""

    async def _get_recent_context(self, umo: str, limit: int) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        try:
            cm = self.context.conversation_manager
            cid = await cm.get_curr_conversation_id(umo)
            if not cid:
                return []
            conv = await cm.get_conversation(umo, cid)
            if not conv or not conv.history:
                return []
            history = (
                json.loads(conv.history)
                if isinstance(conv.history, str)
                else conv.history
            )
            if not isinstance(history, list):
                return []
            formatted: list[dict[str, str]] = []
            for msg in history:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", ""))
                if role not in ("user", "assistant"):
                    continue
                content = self._extract_msg_text(msg.get("content"))
                if content:
                    formatted.append({"role": role, "content": content[:300]})
            return formatted[-limit:]
        except Exception as e:
            if self._is_debug():
                logger.warning(f"[BetaTTS] 读取最近上下文失败: {e}")
            return []

    def _get_target_language(self, event: AstrMessageEvent) -> str:
        """本轮朗读语言：工具参数优先，其次插件配置；空字符串表示保持原文语言。"""
        from_tool = str(event.get_extra("_beta_tts_language", "") or "").strip()
        if from_tool:
            return from_tool
        return resolve_tts_language(
            str(self._cfg("llm_optimizer_settings", "tts_language", "") or "")
        )

    def _resolve_minimax_model_name(self, tts_provider: Any) -> str:
        hint = str(self._cfg("model_settings", "minimax_model_hint", "auto") or "auto").strip()
        if hint and hint != "auto":
            return hint
        model_name = ""
        if hasattr(tts_provider, "get_model"):
            model_name = str(tts_provider.get_model() or "").strip()
        if not model_name:
            p_cfg = getattr(tts_provider, "provider_config", {}) or {}
            model_name = str(p_cfg.get("model", "") or "").strip()
        return model_name or "speech-2.8-hd"

    async def _run_llm_optimizer(
        self,
        event: AstrMessageEvent,
        text: str,
        tts_provider: Any,
        *,
        force_tts: bool = False,
        target_language: str = "",
    ) -> dict[str, Any] | None:
        umo = event.unified_msg_origin
        llm_id = str(self._cfg("model_settings", "llm_provider_id", "") or "").strip()
        if not llm_id:
            try:
                using_provider = self.context.get_using_provider(umo=umo)
                if using_provider:
                    llm_id = using_provider.meta().id
            except Exception:
                llm_id = ""

        if not llm_id:
            logger.warning("[BetaTTS] 未配置语音优化小模型，跳过优化直接朗读原文")
            return None

        allow_interjections = bool(
            self._cfg("llm_optimizer_settings", "allow_interjections", True)
        )
        allow_pauses = bool(self._cfg("llm_optimizer_settings", "allow_pauses", True))
        allow_sfx = bool(
            self._cfg("llm_optimizer_settings", "allow_sound_effects", False)
        )
        allow_prosody = bool(
            self._cfg("llm_optimizer_settings", "allow_prosody_control", True)
        )
        can_speak_guidelines = str(
            self._cfg("llm_optimizer_settings", "can_speak_guidelines", "") or ""
        ).strip()
        ctx_cnt = int(
            self._cfg("llm_optimizer_settings", "context_message_count", 4) or 4
        )
        model_name = self._resolve_minimax_model_name(tts_provider)
        custom_prompt = str(
            self._cfg("llm_optimizer_settings", "custom_optimize_prompt", "") or ""
        ).strip()

        guidelines = (
            can_speak_guidelines
            or "日常对话、问候、故事、解释和情绪表达都适合朗读；仅纯代码块、长链接、复杂表格或报错堆栈不适合朗读。如果用户在最新消息中明确要求朗读/用语音，或 ai_forced_voice 为 true，应尽量判定 can_speak=true 并做口语化精简。"
        )
        spec = get_minimax_spec(model_name=model_name)
        recent_context = await self._get_recent_context(umo, ctx_cnt)
        user_msg = str(getattr(event, "message_str", "") or "")[:300]
        is_group = bool(event.get_group_id()) if hasattr(event, "get_group_id") else (":GroupMessage:" in umo)
        sender_name = str(event.get_sender_name() or "").strip() if hasattr(event, "get_sender_name") else ""
        if self._is_debug():
            logger.info(
                f"[BetaTTS] 上下文注入: 场景={'群聊' if is_group else '私聊'}, "
                f"历史条数={len(recent_context)}, 当前用户={sender_name or '-'}, 当前消息={user_msg!r}, "
                f"朗读语言={target_language or '原文'}"
            )
        system_prompt, user_prompt = build_optimizer_prompts(
            spec,
            text=text,
            guidelines=guidelines,
            recent_context=recent_context,
            user_msg=user_msg,
            force_tts=force_tts,
            is_group=is_group,
            sender_name=sender_name,
            allow_interjections=allow_interjections,
            allow_pauses=allow_pauses,
            allow_sfx=allow_sfx,
            allow_prosody=allow_prosody,
            custom_prompt=custom_prompt,
            target_language=target_language,
        )

        if self._is_prompt_log_enabled():
            logger.info(f"[BetaTTS] 小模型完整上下文与输入:\n{user_prompt}")

        try:
            resp = await self.context.llm_generate(
                chat_provider_id=llm_id,
                prompt=user_prompt,
                system_prompt=system_prompt,
            )
            raw = (resp.completion_text or "").strip()
            parsed = self._parse_json_object(raw)
            if self._is_debug():
                logger.info(f"[BetaTTS] 小模型优化结果: {parsed}")
            return parsed
        except Exception as e:
            logger.warning(f"[BetaTTS] 小模型优化失败，回退原文: {e}")
            return None

    @staticmethod
    def _parse_json_object(raw: str) -> dict[str, Any] | None:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        try:
            data = json.loads(cleaned)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            m = re.search(r"\{[\s\S]*\}", cleaned)
            if not m:
                return None
            try:
                data = json.loads(m.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None

    def _sanitize_by_switches(self, text: str, *, model_name: str = "") -> str:
        spec = get_minimax_spec(model_name=model_name)
        return sanitize_text_for_spec(
            text,
            spec,
            allow_interjections=bool(
                self._cfg("llm_optimizer_settings", "allow_interjections", True)
            ),
            allow_pauses=bool(
                self._cfg("llm_optimizer_settings", "allow_pauses", True)
            ),
        )

    # =========================================================================
    # 分段语音：每段单独优化、合成
    # =========================================================================

    async def _speak_segment(self, event: AstrMessageEvent, tts_provider: Any, text: str) -> str:
        """一段文字：小模型优化后走 MiniMax 中转；判定不朗读时返回空路径。"""
        target_language = self._get_target_language(event)
        opt = await self._run_llm_optimizer(
            event, text, tts_provider, force_tts=True, target_language=target_language
        )
        if opt is not None and opt.get("can_speak") in (False, "false", "False"):
            return ""
        if opt is None and "```" in text:
            return ""
        prosody = dict(opt or {})
        if target_language and opt is not None:
            # 朗读语言已确定时不采用小模型自选的 language_boost
            prosody["language_boost"] = target_language
        speak_text = self._sanitize_by_switches(
            (opt or {}).get("text") or text,
            model_name=self._resolve_minimax_model_name(tts_provider),
        )
        if not speak_text.strip():
            return ""
        try:
            return await self._synthesize_audio(
                tts_provider=tts_provider,
                text=speak_text,
                emotion=prosody.get("emotion") or "auto",
                sound_effect=prosody.get("sound_effects") or "none",
                prosody=prosody,
            )
        except Exception as e:
            logger.warning(f"[BetaTTS] 分段语音合成失败，这段只发文字: {e}")
            return ""

    # =========================================================================
    # 非流式分段回复：照 AstrBot 的分段规则切段，每段一条语音
    # =========================================================================

    def _split_like_astrbot(self, event: AstrMessageEvent, text: str) -> list[str]:
        """按当前会话的“分段回复”设置切分文本（与 AstrBot result_decorate 阶段一致）。"""
        try:
            conf = self.context.get_config(umo=event.unified_msg_origin)
            seg_cfg = conf.get("platform_settings", {}).get("segmented_reply", {})
        except Exception:
            return [text]
        if not seg_cfg.get("enable", False):
            return [text]
        if event.get_platform_name() in ("qq_official_webhook", "weixin_official_account", "dingtalk"):
            return [text]
        if len(text) > int(seg_cfg.get("words_count_threshold", 150) or 0):
            return [text]

        if seg_cfg.get("split_mode", "regex") == "words":
            words = seg_cfg.get("split_words") or ["。", "？", "！", "~", "…"]
            escaped = sorted((re.escape(w) for w in words), key=len, reverse=True)
            parts = []
            for content, _ in re.findall(f"(.*?({'|'.join(escaped)})|.+$)", text, re.DOTALL):
                for w in words:
                    if content.endswith(w):
                        content = content[: -len(w)]
                        break
                parts.append(content)
        else:
            try:
                parts = re.findall(seg_cfg.get("regex", ""), text, re.DOTALL | re.MULTILINE)
            except re.error:
                parts = re.findall(r".*?[。？！~…]+|.+$", text, re.DOTALL | re.MULTILINE)

        cleanup = seg_cfg.get("content_cleanup_rule", "")
        segments = []
        for part in parts:
            if not isinstance(part, str):
                continue
            if cleanup:
                try:
                    part = re.sub(cleanup, "", part)
                except re.error:
                    pass
            if part.strip():
                segments.append(part.strip())
        return segments or [text]

    async def _send_segmented_voice(
        self, event: AstrMessageEvent, result: Any, segments: list[str], tts_provider: Any
    ) -> None:
        """每段并发合成语音，按段排好消息链；某段不朗读或失败时保留这段文字。"""

        async def one(seg: str) -> str:
            try:
                return await self._speak_segment(event, tts_provider, seg)
            except Exception as e:
                logger.warning(f"[BetaTTS] 分段语音合成失败，保留文字: {e}")
                return ""

        paths = await asyncio.gather(*(one(seg) for seg in segments))
        if not any(paths):
            return

        dual_output = bool(self._cfg("trigger_settings", "dual_output", False))
        parts: list[Any] = []
        for seg, path in zip(segments, paths):
            if path:
                parts.append(await self._build_record_component(path, seg))
                if dual_output:
                    parts.append(Plain(seg))
            else:
                parts.append(Plain(seg))

        new_chain: list[Any] = []
        inserted = False
        for comp in result.chain:
            if isinstance(comp, Plain):
                if not inserted:
                    new_chain.extend(parts)
                    inserted = True
            else:
                new_chain.append(comp)
        result.chain = new_chain

    # =========================================================================
    # 流式输出：AstrBot 实时分段时每切出一句就调用一次 event.send，逐句发语音
    # =========================================================================

    def _hook_segmented_stream(self, event: AstrMessageEvent) -> None:
        """只包装本条消息的 event。QQ 等不支持流式的平台在“实时分段”策略下，
        AstrBot 会按句调用 event.send；这期间把每句纯文字也合成语音发出。"""
        # Live 模式（WebChat 实时语音）的流里是音频，不处理
        if event.get_extra("_beta_tts_stream_hooked", False) or event.get_extra("action_type") == "live":
            return
        event.set_extra("_beta_tts_stream_hooked", True)
        original_streaming = event.send_streaming
        original_send = event.send

        async def sentence_send(message: Any) -> Any:
            comps = getattr(message, "chain", None) or []
            if len(comps) != 1 or not isinstance(comps[0], Plain) or not comps[0].text.strip():
                return await original_send(message)
            text = await self._voice_for_sentence(event, comps[0].text, original_send)
            if text:
                return await original_send(MessageChain(chain=[Plain(text)]))
            return None

        async def send_streaming(generator: Any, use_fallback: bool = False) -> Any:
            if not use_fallback:
                return await original_streaming(generator, use_fallback)
            event.set_extra("_beta_tts_segmented", True)
            had_own_send = "send" in vars(event)
            event.send = sentence_send
            try:
                return await original_streaming(generator, use_fallback)
            finally:
                if had_own_send:
                    event.send = original_send
                else:
                    del event.send

        event.send_streaming = send_streaming

    async def _voice_for_sentence(self, event: AstrMessageEvent, text: str, send: Any) -> str:
        """处理流式分段的一句：需要时合成并发送语音。返回仍需发送的文字（空字符串表示不发文字）。"""
        enable_tag = bool(self._cfg("trigger_settings", "enable_voice_tag", True))
        voice_tag = str(self._cfg("trigger_settings", "voice_tag", "[voice]") or "[voice]")
        text, has_tag = self._strip_voice_tag(text, voice_tag if enable_tag else "")
        if has_tag:
            event.set_extra("_beta_tts_stream_forced", True)
        if not text:
            return ""

        forced = bool(event.get_extra("_beta_tts_tool_requested", False)) or bool(
            event.get_extra("_beta_tts_stream_forced", False)
        )
        if not forced:
            # 概率每条回复只掷一次
            hit = event.get_extra("_beta_tts_stream_hit", None)
            if hit is None:
                _, prob = self._get_profile_probability(event.unified_msg_origin)
                hit = random.random() <= prob
                event.set_extra("_beta_tts_stream_hit", hit)
            if not hit:
                return text

        tts_provider = await self._resolve_tts_provider(event.unified_msg_origin)
        if tts_provider is None:
            return text
        try:
            audio_path = await self._speak_segment(event, tts_provider, text)
        except Exception as e:
            logger.warning(f"[BetaTTS] 流式分段语音合成失败，只发文字: {e}")
            return text
        if not audio_path:
            return text

        dual_output = bool(self._cfg("trigger_settings", "dual_output", False))
        if dual_output:
            await send(MessageChain(chain=[Plain(text)]))
        await send(MessageChain(chain=[await self._build_record_component(audio_path, text)]))
        return ""

    # =========================================================================
    # 第 4 步：对接 minimaxTTS-openai-adapter 与 Record 组装
    # =========================================================================

    async def _resolve_tts_provider(self, umo: str):
        tts_id = str(self._cfg("model_settings", "tts_provider_id", "") or "").strip()
        if tts_id:
            provider = self.context.get_provider_by_id(tts_id)
            if provider is not None:
                return provider
        return await self.context.get_using_tts_provider_async(umo)

    async def _synthesize_audio(
        self,
        *,
        tts_provider: Any,
        text: str,
        emotion: str,
        sound_effect: str,
        prosody: dict[str, Any] | None = None,
    ) -> str:
        meta_type = ""
        if hasattr(tts_provider, "meta"):
            meta_type = str(tts_provider.meta().type or "")

        # 对接 OpenAI TTS 兼容的 minimaxTTS-openai-adapter
        if meta_type == "openai_tts_api":
            return await self._call_minimax_adapter(
                tts_provider=tts_provider,
                text=text,
                emotion=emotion,
                sound_effect=sound_effect,
                prosody=prosody or {},
            )

        # 兜底：若选了其他 TTS Provider，走标准 get_audio
        return await tts_provider.get_audio(text)

    async def _call_minimax_adapter(
        self,
        *,
        tts_provider: Any,
        text: str,
        emotion: str,
        sound_effect: str,
        prosody: dict[str, Any],
    ) -> str:
        return await call_minimax_adapter(
            http_client=self._http_client,
            tts_provider=tts_provider,
            text=text,
            emotion=emotion,
            sound_effect=sound_effect,
            prosody=prosody,
            allow_prosody_control=bool(
                self._cfg("llm_optimizer_settings", "allow_prosody_control", True)
            ),
            debug_mode=self._is_debug(),
        )

    async def _build_record_component(self, audio_path: str, text: str) -> Record:
        global_cfg = self.context.get_config()
        tts_cfg = global_cfg.get("provider_tts_settings", {})
        use_file_service = bool(tts_cfg.get("use_file_service", False))
        callback_api_base = str(global_cfg.get("callback_api_base", "") or "")

        url = None
        if use_file_service and callback_api_base:
            token = await file_token_service.register_file(audio_path)
            url = f"{callback_api_base}/api/file/{token}"

        return Record(
            file=url or audio_path,
            url=url or audio_path,
            text=text,
        )

    # =========================================================================
    # 管理员命令：查看与快捷调整分组概率
    # =========================================================================

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_sync")
    async def cmd_sync_profiles(self, event: AstrMessageEvent):
        """从 AstrBot 原生各配置分组重新拉取 trigger_probability 覆盖刷新插件列表。"""
        count = self._sync_profile_probabilities(force_from_native=True)
        mapping = self._parse_profile_probabilities()
        lines = [f"✅ 已从 AstrBot 原生配置同步 {count} 个分组概率："]
        for name, prob in mapping.items():
            lines.append(f"• {name}: {prob:.2f}")
        yield event.plain_result("\n".join(lines))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_profiles")
    async def cmd_list_profiles(self, event: AstrMessageEvent):
        """查看当前所有 AstrBot 配置分组及其语音触发概率。"""
        self._sync_profile_probabilities()
        mapping = self._parse_profile_probabilities()
        current_name, current_prob = self._get_profile_probability(
            event.unified_msg_origin
        )
        lines = ["📊 小贝的智能语音优化（MiniMax专用）分组概率："]
        for name, prob in mapping.items():
            mark = " ← 当前会话" if name == current_name else ""
            lines.append(f"• {name}: {prob:.2f}{mark}")
        lines.append("\n修改命令：/beta_tts_prob 分组名 概率（如 /beta_tts_prob default 0.5）")
        yield event.plain_result("\n".join(lines))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_prob")
    async def cmd_set_prob(self, event: AstrMessageEvent):
        """设置指定配置分组的语音触发概率。"""
        parts = event.message_str.strip().split()
        if len(parts) < 3:
            yield event.plain_result("用法：/beta_tts_prob <分组名> <0~1概率>")
            return

        target_name = parts[1].strip()
        try:
            new_prob = max(0.0, min(1.0, float(parts[2].strip())))
        except ValueError:
            yield event.plain_result("❌ 概率必须是 0 到 1 之间的数字，例如 0.5")
            return

        trig = self.config.get("trigger_settings")
        if not isinstance(trig, dict):
            yield event.plain_result("❌ 配置格式异常")
            return

        raw_list = list(trig.get("profile_probabilities") or [])
        updated = False
        new_list = []
        for item in raw_list:
            if isinstance(item, str) and "|" in item:
                k, _ = item.split("|", 1)
                if k.strip() == target_name:
                    new_list.append(f"{target_name}|{new_prob}")
                    updated = True
                    continue
            new_list.append(item)

        if not updated:
            new_list.append(f"{target_name}|{new_prob}")

        trig["profile_probabilities"] = new_list
        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()

        yield event.plain_result(f"✅ 已将分组 '{target_name}' 的语音概率更新为 {new_prob:.2f}")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_lang")
    async def cmd_set_language(self, event: AstrMessageEvent):
        """查看或设置语音朗读语言。/beta_tts_lang 英语 切换，/beta_tts_lang off 恢复朗读原文。"""
        parts = event.message_str.strip().split(maxsplit=1)
        arg = parts[1].strip() if len(parts) > 1 else ""

        opt_cfg = self.config.get("llm_optimizer_settings")
        if not isinstance(opt_cfg, dict):
            yield event.plain_result("❌ 配置格式异常")
            return

        if not arg:
            current = resolve_tts_language(str(opt_cfg.get("tts_language", "") or ""))
            yield event.plain_result(
                f"🌐 当前朗读语言：{current or '原文（不翻译）'}\n"
                "用法：/beta_tts_lang <语言>，如 English、日语、粤语、ko\n"
                "/beta_tts_lang off 恢复朗读原文"
            )
            return

        target = resolve_tts_language(arg)
        opt_cfg["tts_language"] = target
        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()
        if target:
            yield event.plain_result(f"✅ 语音改为用 {target} 朗读，文字消息保持原文")
        else:
            yield event.plain_result("✅ 已恢复朗读原文，不再翻译")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @filter.command("beta_tts_debug")
    async def cmd_toggle_debug(self, event: AstrMessageEvent):
        """快捷开关调试日志（debug_mode）或完整上下文日志（log_prompt_detail）。"""
        parts = event.message_str.strip().split()
        arg = parts[1].strip().lower() if len(parts) > 1 else ""

        if arg in ("prompt", "context", "ctx"):
            new_val = not self._is_prompt_log_enabled()
            self.config["log_prompt_detail"] = new_val
            if isinstance(self.config, AstrBotConfig):
                self.config.save_config()
            state = "开启" if new_val else "关闭"
            yield event.plain_result(f"✅ 已{state}完整上下文与提示词日志（log_prompt_detail={new_val}）")
            return

        if arg in ("on", "true", "1", "开"):
            new_val = True
        elif arg in ("off", "false", "0", "关"):
            new_val = False
        else:
            new_val = not self._is_debug()

        self.config["debug_mode"] = new_val
        if isinstance(self.config, AstrBotConfig):
            self.config.save_config()
        state = "开启" if new_val else "关闭"
        yield event.plain_result(
            f"✅ 已{state}调试日志（debug_mode={new_val}）。\n"
            f"如需同时查看完整注入上下文，可发送：/beta_tts_debug context"
        )
