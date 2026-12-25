/**
 * profiles.js — Hồ sơ người được đo, lưu trên máy chủ theo nhóm gia đình.
 * Bản app cũ lưu danh sách hồ sơ ngay trên điện thoại; loadOldProfiles / moveOldProfiles đưa
 * các hồ sơ đó (kèm lịch sử đo) vào nhóm.
 */

import { Preferences } from '@capacitor/preferences'
import api from '../services/apiService'

const OLD_KEY = 'profiles'
const LEFTOVER_KEY = 'profilesNotMoved'      // hồ sơ không có trên máy chủ hiện tại: giữ lại, không hỏi nữa

export const loadProfiles = () => api.families.patients()

/** Thêm mới, hoặc sửa nếu có id. */
export const saveProfile = (id, data) =>
  (id ? api.families.updatePatient(id, data) : api.families.createPatient(data))

export async function loadOldProfiles() {
  const { value } = await Preferences.get({ key: OLD_KEY })
  try { return value ? JSON.parse(value) : [] } catch { return [] }
}

/** Trả { moved, missing }: số hồ sơ đã vào nhóm và số không tìm thấy trên máy chủ. */
export async function moveOldProfiles() {
  const old = await loadOldProfiles()
  if (!old.length) return { moved: 0, missing: 0 }
  const done = await api.families.attach(old.map(({ id, full_name, birth_year }) => ({ id, full_name, birth_year })))
  const ids = new Set(done.map((p) => p.id))
  const left = old.filter((p) => !ids.has(p.id))
  if (left.length) await Preferences.set({ key: LEFTOVER_KEY, value: JSON.stringify(left) })
  await Preferences.remove({ key: OLD_KEY })
  return { moved: ids.size, missing: left.length }
}
