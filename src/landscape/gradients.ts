import type { Landscape } from './loss'

export const gradientAt = (
  x: number,
  y: number,
  landscape: Landscape
): { gx: number; gy: number } => {
  const { gaussians, quadCoeff, saddleCoeff } = landscape
  let gx = 2 * quadCoeff * x + saddleCoeff * y
  let gy = 2 * quadCoeff * y + saddleCoeff * x

  for (const gaussian of gaussians) {
    const dx = x - gaussian.cx
    const dy = y - gaussian.cy
    const sigmaSq = gaussian.sigma * gaussian.sigma
    const expTerm = Math.exp(-(dx * dx + dy * dy) / (2 * sigmaSq))
    const scale = (gaussian.amp * expTerm) / sigmaSq
    gx += -scale * dx
    gy += -scale * dy
  }

  return { gx, gy }
}
