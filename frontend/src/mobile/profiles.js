/**
 * profiles.js — Hồ sơ người đo lưu trên điện thoại (không cần đăng nhập).
 * Mỗi hồ sơ là 1 bệnh nhân trên backend; điện thoại chỉ nhớ danh sách id + thông tin hiển thị.
 */

import { Preferences } from '@capacitor/preferences'
import api from '../services/apiService'

const KEY = 'profiles'

export async function loadProfiles() {
  const { value } = await Preferences.get({ key: KEY })
  try { return value ? JSON.parse(value) : [] } catch { return [] }
}

async function saveProfiles(list) {
  await Preferences.set({ key: KEY, value: JSON.stringify(list) })
}

/** Tạo bệnh nhân trên backend rồi lưu vào danh sách trên máy. */
export async function addProfile({ full_name, birth_year, gender }) {
  const p = await api.patients.create({ full_name, birth_year, gender })
  const list = await loadProfiles()
  const profile = { id: p.id, full_name: p.full_name, birth_year: p.birth_year, gender: p.gender }
  await saveProfiles([...list, profile])
  return profile
}

/** Chỉ xoá khỏi điện thoại; dữ liệu trên server giữ nguyên. */
export async function removeProfile(id) {
  const list = await loadProfiles()
  await saveProfiles(list.filter((p) => p.id !== id))
}
