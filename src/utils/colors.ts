const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value))

const hexToRgb = (hex: string) => {
  const normalized = hex.replace('#', '')
  const value =
    normalized.length === 3
      ? normalized
          .split('')
          .map((char) => char + char)
          .join('')
      : normalized
  const intVal = parseInt(value, 16)
  return {
    r: (intVal >> 16) & 255,
    g: (intVal >> 8) & 255,
    b: intVal & 255,
  }
}

const rgbToHex = (r: number, g: number, b: number) => {
  const toHex = (val: number) => val.toString(16).padStart(2, '0')
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`
}

const blend = (base: string, target: string, t: number) => {
  const baseRgb = hexToRgb(base)
  const targetRgb = hexToRgb(target)
  const mix = (a: number, b: number) => Math.round(a + (b - a) * t)
  return rgbToHex(
    mix(baseRgb.r, targetRgb.r),
    mix(baseRgb.g, targetRgb.g),
    mix(baseRgb.b, targetRgb.b)
  )
}

const SHADE_STEPS = [0, 0.12, 0.24, -0.1, -0.2, 0.36]
const LIGHTEN_COLOR = '#ffffff'
const DARKEN_COLOR = '#1a1a1a'
const MAX_SHADE_FACTOR = 0.5

export const shadeColor = (base: string, index: number) => {
  const step = SHADE_STEPS[index % SHADE_STEPS.length]
  const factor = clamp(Math.abs(step), 0, MAX_SHADE_FACTOR)
  return step >= 0 ? blend(base, LIGHTEN_COLOR, factor) : blend(base, DARKEN_COLOR, factor)
}
