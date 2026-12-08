/**
 * feedback.js — Giọng nói, rung, giữ màn hình sáng cho app điện thoại.
 * Người đi bộ không nhìn màn hình → mọi mốc quan trọng đều có giọng đọc + rung.
 * Mọi hàm đều "nuốt" lỗi: máy không có giọng tiếng Việt / không rung được thì bỏ qua.
 */

import { TextToSpeech } from '@capacitor-community/text-to-speech'
import { Haptics } from '@capacitor/haptics'
import { KeepAwake } from '@capacitor-community/keep-awake'

let voiceEnabled = true

export function setVoiceEnabled(on) { voiceEnabled = on }

export async function speak(text) {
  if (!voiceEnabled) return
  try {
    await TextToSpeech.stop()
    await TextToSpeech.speak({ text, lang: 'vi-VN', rate: 0.9, pitch: 1.0, volume: 1.0 })
  } catch (err) {
    console.warn('[TTS]', err?.message ?? err)
  }
}

export async function vibrate(ms = 400) {
  try { await Haptics.vibrate({ duration: ms }) } catch (_) {}
}

export async function keepScreenOn(on) {
  try { on ? await KeepAwake.keepAwake() : await KeepAwake.allowSleep() } catch (_) {}
}
