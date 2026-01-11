import type { Optimizer } from '../types/optimizer'
import { createBaseState } from '../types/optimizer'

export const adamw: Optimizer = {
  name: 'AdamW',
  color: '#4cc9f0',
  state: createBaseState(),
  step: (state, grad, params, t) => {
    const mX = params.beta1 * state.mX + (1 - params.beta1) * grad.gx
    const mY = params.beta1 * state.mY + (1 - params.beta1) * grad.gy
    const vX = params.beta2 * state.vX + (1 - params.beta2) * grad.gx * grad.gx
    const vY = params.beta2 * state.vY + (1 - params.beta2) * grad.gy * grad.gy

    const mHatX = mX / (1 - Math.pow(params.beta1, t))
    const mHatY = mY / (1 - Math.pow(params.beta1, t))
    const vHatX = vX / (1 - Math.pow(params.beta2, t))
    const vHatY = vY / (1 - Math.pow(params.beta2, t))

    const denomX = Math.sqrt(vHatX) + params.epsilon
    const denomY = Math.sqrt(vHatY) + params.epsilon

    const x =
      state.x -
      params.lr * (mHatX / denomX + params.weightDecay * state.x)
    const y =
      state.y -
      params.lr * (mHatY / denomY + params.weightDecay * state.y)

    return {
      ...state,
      x,
      y,
      mX,
      mY,
      vX,
      vY,
      mHatX,
      mHatY,
      vHatX,
      vHatY,
      vx: 0,
      vy: 0,
      lookaheadX: state.x,
      lookaheadY: state.y,
      step: t,
    }
  },
}
