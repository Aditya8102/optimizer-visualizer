export interface Gaussian {
  cx: number
  cy: number
  amp: number
  sigma: number
}

export interface Landscape {
  gaussians: Gaussian[]
  quadCoeff: number
  saddleCoeff: number
  domain: { minX: number; maxX: number; minY: number; maxY: number }
  seed: number
}

const DOMAIN_LIMIT = 4.5
const GAUSSIAN_COUNT = 7
const BASE_GAUSSIAN_SPREAD = 3.6
const BASE_GAUSSIAN_AMP = 1.1
const NEGATIVE_AMP_SCALE = 0.8
const POSITIVE_AMP_SCALE = 1.1
const GAUSSIAN_SIGMA_BASE = 0.6
const GAUSSIAN_SIGMA_SPREAD = 0.9
const VALLEY_CENTER_SPREAD = 2.5
const VALLEY_AMP = -2.8
const VALLEY_SIGMA_BASE = 0.9
const VALLEY_SIGMA_SPREAD = 0.4
const QUADRATIC_COEFF = 0.05
const SADDLE_COEFF = 0.04
const DEFAULT_SAMPLE_RESOLUTION = 160
const START_X_FACTOR = 0.65
const START_Y_FACTOR = 0.55

const mulberry32 = (seed: number) => {
  let t = seed >>> 0
  return () => {
    t += 0x6d2b79f5
    let r = Math.imul(t ^ (t >>> 15), 1 | t)
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r)
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296
  }
}

export const createLandscape = (seed = Date.now()): Landscape => {
  const rng = mulberry32(seed)
  const domain = {
    minX: -DOMAIN_LIMIT,
    maxX: DOMAIN_LIMIT,
    minY: -DOMAIN_LIMIT,
    maxY: DOMAIN_LIMIT,
  }
  const gaussians: Gaussian[] = []

  const strongValley: Gaussian = {
    cx: (rng() * 2 - 1) * VALLEY_CENTER_SPREAD,
    cy: (rng() * 2 - 1) * VALLEY_CENTER_SPREAD,
    amp: VALLEY_AMP,
    sigma: VALLEY_SIGMA_BASE + rng() * VALLEY_SIGMA_SPREAD,
  }
  gaussians.push(strongValley)

  for (let i = 0; i < GAUSSIAN_COUNT; i += 1) {
    const amp = (rng() * 2 - 1) * BASE_GAUSSIAN_AMP
    gaussians.push({
      cx: (rng() * 2 - 1) * BASE_GAUSSIAN_SPREAD,
      cy: (rng() * 2 - 1) * BASE_GAUSSIAN_SPREAD,
      amp: amp < 0 ? amp * NEGATIVE_AMP_SCALE : amp * POSITIVE_AMP_SCALE,
      sigma: GAUSSIAN_SIGMA_BASE + rng() * GAUSSIAN_SIGMA_SPREAD,
    })
  }

  return {
    gaussians,
    quadCoeff: QUADRATIC_COEFF,
    saddleCoeff: SADDLE_COEFF,
    domain,
    seed,
  }
}

export const lossAt = (x: number, y: number, landscape: Landscape): number => {
  const { gaussians, quadCoeff, saddleCoeff } = landscape
  let value = quadCoeff * (x * x + y * y) + saddleCoeff * x * y

  for (const gaussian of gaussians) {
    const dx = x - gaussian.cx
    const dy = y - gaussian.cy
    const denom = 2 * gaussian.sigma * gaussian.sigma
    value += gaussian.amp * Math.exp(-(dx * dx + dy * dy) / denom)
  }

  return value
}

export const sampleLossRange = (
  landscape: Landscape,
  samples = DEFAULT_SAMPLE_RESOLUTION
): { min: number; max: number } => {
  const { minX, maxX, minY, maxY } = landscape.domain
  let min = Number.POSITIVE_INFINITY
  let max = Number.NEGATIVE_INFINITY

  for (let ix = 0; ix < samples; ix += 1) {
    const x = minX + (ix / (samples - 1)) * (maxX - minX)
    for (let iy = 0; iy < samples; iy += 1) {
      const y = minY + (iy / (samples - 1)) * (maxY - minY)
      const value = lossAt(x, y, landscape)
      if (value < min) min = value
      if (value > max) max = value
    }
  }

  return { min, max }
}

export const getDefaultStartPoint = (landscape: Landscape) => {
  const { maxX, maxY } = landscape.domain
  return { x: maxX * START_X_FACTOR, y: maxY * START_Y_FACTOR }
}
