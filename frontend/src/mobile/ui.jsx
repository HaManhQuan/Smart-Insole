/**
 * ui.jsx — Thành phần giao diện dùng chung cho app điện thoại (người cao tuổi).
 * Nguyên tắc: chữ ≥ 22px, nút cao ≥ 72px, tương phản cao, luôn có chữ (không chỉ biểu tượng),
 * mỗi màn hình 1 việc chính.
 */

export const C = {
  bg: '#FFFFFF', text: '#111827', muted: '#4B5563', line: '#D1D5DB', soft: '#F3F4F6',
  primary: '#1D4ED8', green: '#15803D', amber: '#B45309', red: '#B91C1C', gray: '#4B5563',
  greenBg: '#DCFCE7', amberBg: '#FEF3C7', redBg: '#FEE2E2', grayBg: '#F3F4F6',
}

export function Screen({ title, onBack, children, footer }) {
  return (
    <div style={st.screen}>
      {(title || onBack) && (
        <header style={st.header}>
          {onBack && <button style={st.back} onClick={onBack}>‹ Quay lại</button>}
          {title && <h1 style={st.title}>{title}</h1>}
        </header>
      )}
      <main style={st.main}>{children}</main>
      {footer && <footer style={st.footer}>{footer}</footer>}
    </div>
  )
}

/** kind: primary | secondary | danger | plain */
export function BigButton({ children, onClick, kind = 'primary', disabled = false, style, type = 'button' }) {
  const k = {
    primary:   { background: C.primary, color: '#fff', border: `3px solid ${C.primary}` },
    secondary: { background: '#fff', color: C.primary, border: `3px solid ${C.primary}` },
    danger:    { background: '#fff', color: C.red, border: `3px solid ${C.red}` },
    plain:     { background: 'transparent', color: C.muted, border: '3px solid transparent', minHeight: 56, fontSize: 22 },
  }[kind]
  return (
    <button type={type} onClick={onClick} disabled={disabled}
      style={{ ...st.big, ...k, ...(disabled ? { opacity: 0.45 } : null), ...style }}>
      {children}
    </button>
  )
}

export function Message({ children, color = C.muted }) {
  return <p style={{ ...st.msg, color }}>{children}</p>
}

export function ConfirmDialog({ text, yes, no, onYes, onNo }) {
  return (
    <div style={st.overlay}>
      <div style={st.dialog}>
        <p style={{ ...st.msg, color: C.text, fontWeight: 700, marginTop: 0 }}>{text}</p>
        <BigButton kind="danger" onClick={onYes}>{yes}</BigButton>
        <BigButton kind="primary" onClick={onNo} style={{ marginTop: 16 }}>{no}</BigButton>
      </div>
    </div>
  )
}

/** Ô nhập có nhãn. */
export function Field({ label, ...input }) {
  return (
    <label>
      <span style={st.fieldLabel}>{label}</span>
      <input style={st.input} autoComplete="off" {...input} />
    </label>
  )
}

/** Lỗi API cho người dùng: câu tiếng Việt từ máy chủ, hoặc báo mất kết nối. */
export function errorText(err) {
  if (err?.status) return typeof err.detail === 'string' ? err.detail : 'Máy chủ báo lỗi, hãy thử lại.'
  return 'Không kết nối được máy chủ. Kiểm tra mạng và địa chỉ máy chủ trong Cài đặt.'
}

export const LABELS = {
  Normal:              { title: 'Bình thường', icon: '✓', color: C.green, bg: C.greenBg },
  Uncertain:           { title: 'Cần đánh giá thêm', icon: '?', color: C.amber, bg: C.amberBg },
  Parkinson:           { title: 'Có dấu hiệu Parkinson', icon: '!', color: C.red, bg: C.redBg },
  'Insufficient data': { title: 'Chưa đủ dữ liệu', icon: '…', color: C.gray, bg: C.grayBg },
}

export const labelOf = (diagnosis) => LABELS[diagnosis] ?? LABELS['Insufficient data']

export const st = {
  screen: {
    minHeight: '100dvh', display: 'flex', flexDirection: 'column', background: C.bg, color: C.text,
    fontFamily: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif', fontSize: 22, lineHeight: 1.4,
    paddingTop: 'env(safe-area-inset-top)', paddingBottom: 'env(safe-area-inset-bottom)', boxSizing: 'border-box',
  },
  header: { padding: '16px 20px 8px' },
  back: {
    background: 'none', border: 'none', color: C.primary, fontSize: 22, fontWeight: 600,
    padding: '8px 0', minHeight: 48, cursor: 'pointer',
  },
  title: { fontSize: 32, fontWeight: 800, margin: '4px 0 0', lineHeight: 1.25 },
  main: { flex: 1, padding: '12px 20px', display: 'flex', flexDirection: 'column', gap: 16 },
  footer: { padding: '12px 20px 24px', display: 'flex', flexDirection: 'column', gap: 12 },
  big: {
    width: '100%', minHeight: 72, borderRadius: 16, fontSize: 26, fontWeight: 700, padding: '12px 20px',
    cursor: 'pointer', boxSizing: 'border-box', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 12,
  },
  msg: { fontSize: 22, margin: '4px 0', textAlign: 'center' },
  overlay: {
    position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.55)', display: 'flex', alignItems: 'center',
    justifyContent: 'center', padding: 20, zIndex: 10,
  },
  dialog: { background: '#fff', borderRadius: 20, padding: 24, width: '100%', maxWidth: 440, boxSizing: 'border-box' },
  input: {
    width: '100%', minHeight: 64, fontSize: 26, padding: '8px 16px', borderRadius: 12, boxSizing: 'border-box',
    border: `3px solid ${C.line}`, color: C.text, background: '#fff',
  },
  fieldLabel: { fontSize: 22, fontWeight: 700, marginBottom: 8, display: 'block' },
}
