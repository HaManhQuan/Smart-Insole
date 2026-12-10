/**
 * walkSpeed.js — Tốc độ đi từ bài đi 10 mét (dùng chung cho app điện thoại và web bác sĩ).
 * Mô hình kết hợp lót giày + tốc độ đi (m/s). Khoảng hợp lệ trùng với backend (0,1–3,0 m/s).
 */

export const WALK_DISTANCE_M = 10
export const SPEED_MIN = 0.1
export const SPEED_MAX = 3.0

/** Số giây đi hết 10 m → m/s (làm tròn 2 chữ số), ngoài khoảng hợp lệ → null. */
export function speedFromSeconds(sec) {
  const t = Number(String(sec ?? '').replace(',', '.'))
  if (!Number.isFinite(t) || t <= 0) return null
  const v = WALK_DISTANCE_M / t
  return v >= SPEED_MIN && v <= SPEED_MAX ? Math.round(v * 100) / 100 : null
}

/** Payload kết thúc phiên: chỉ thêm walk_speed_mps khi có. */
export const endPayload = (speed) => (speed ? { walk_speed_mps: speed } : {})

/** 1.234 → "1,23" */
export const fmtNum = (x, d = 2) => x.toFixed(d).replace('.', ',')
