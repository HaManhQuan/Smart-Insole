/**
 * account.js — Đăng nhập trên app điện thoại (chỉ cần làm 1 lần, token lưu trên máy).
 * Người đo hộ và người thân ở xa có tài khoản; người được đo chỉ là hồ sơ trong nhóm gia đình.
 */
import { Preferences } from '@capacitor/preferences'
import api, { setAuthToken } from '../services/apiService'

const KEY = 'authToken'

async function store(token) {
  setAuthToken(token)
  if (token) await Preferences.set({ key: KEY, value: token })
  else await Preferences.remove({ key: KEY })
}

/** Đọc token đã lưu khi mở app. Trả false nếu chưa đăng nhập. */
export async function restoreToken() {
  const { value } = await Preferences.get({ key: KEY })
  setAuthToken(value)
  return !!value
}

export async function login(phone, password) {
  const { token } = await api.auth.login({ phone, password })
  await store(token)
}

export async function register(phone, displayName, password) {
  const { token } = await api.auth.register({ phone, display_name: displayName, password })
  await store(token)
}

/** Quên token trên máy (token hết hạn, hoặc đổi sang máy chủ khác). */
export const forgetToken = () => store(null)

export async function logout() {
  try { await api.auth.logout() } catch { /* mất mạng: vẫn đăng xuất trên máy */ }
  await store(null)
}
