const BOX_MULLER_SCALE = -2
const TWO_PI = Math.PI * 2
const MIN_BATCH_SIZE = 1

export const gaussianRandom = (): number => {
  let u = 0
  let v = 0
  while (u === 0) u = Math.random()
  while (v === 0) v = Math.random()
  return Math.sqrt(BOX_MULLER_SCALE * Math.log(u)) * Math.cos(TWO_PI * v)
}

export const noisyGradient = (
  grad: { gx: number; gy: number },
  noise: number,
  batchSize: number
): { gx: number; gy: number } => {
  const scale = noise / Math.sqrt(Math.max(MIN_BATCH_SIZE, batchSize))
  return {
    gx: grad.gx + gaussianRandom() * scale,
    gy: grad.gy + gaussianRandom() * scale,
  }
}
