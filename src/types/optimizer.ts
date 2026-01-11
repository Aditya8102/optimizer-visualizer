export interface OptimizerState {
  x: number
  y: number
  vx: number
  vy: number
  mX: number
  mY: number
  vX: number
  vY: number
  accX: number
  accY: number
  mHatX: number
  mHatY: number
  vHatX: number
  vHatY: number
  lookaheadX: number
  lookaheadY: number
  step: number
}

export interface HyperParams {
  lr: number
  momentum: number
  beta1: number
  beta2: number
  epsilon: number
  weightDecay: number
  noise: number
  batchSize: number
}

export interface Optimizer {
  name: string
  color: string
  state: OptimizerState
  step(
    state: OptimizerState,
    grad: { gx: number; gy: number },
    params: HyperParams,
    t: number
  ): OptimizerState
}

export type ParamKey = keyof HyperParams

export interface ParamControl {
  key: ParamKey
  label: string
  min: number
  max: number
  step: number
}

export type BaseOptimizerKey =
  | 'gd'
  | 'sgd'
  | 'minibatch'
  | 'momentum'
  | 'nag'
  | 'adagrad'
  | 'rmsprop'
  | 'adam'
  | 'adamw'
  | 'nadam'

export interface OptimizerDefinition {
  key: BaseOptimizerKey
  name: string
  optimizer: Optimizer
  description: string
  defaultParams: HyperParams
  controls: ParamControl[]
  usesMomentum: boolean
  usesLookahead: boolean
  lookaheadMode?: 'nag' | 'nadam'
  baseColor: string
}

export interface OptimizerInstance {
  id: string
  baseOptimizer: BaseOptimizerKey
  label: string
  color: string
  hyperparams: HyperParams
  state: OptimizerState
  visible: boolean
}

export interface OptimizerRuntimeStats {
  id: string
  label: string
  baseOptimizer: BaseOptimizerKey
  color: string
  visible: boolean
  position: { x: number; y: number }
  loss: number
  grad: { gx: number; gy: number }
  velocity?: { vx: number; vy: number }
  m?: { x: number; y: number }
  v?: { x: number; y: number }
  acc?: { x: number; y: number }
  mHat?: { x: number; y: number }
  vHat?: { x: number; y: number }
}

export interface HistorySeries {
  loss: number[]
  gradNorm: number[]
  stepSize: number[]
}

export interface HistoryStore {
  maxLength: number
  series: Map<string, HistorySeries>
}

export const createBaseState = (x = 0, y = 0): OptimizerState => ({
  x,
  y,
  vx: 0,
  vy: 0,
  mX: 0,
  mY: 0,
  vX: 0,
  vY: 0,
  accX: 0,
  accY: 0,
  mHatX: 0,
  mHatY: 0,
  vHatX: 0,
  vHatY: 0,
  lookaheadX: x,
  lookaheadY: y,
  step: 0,
})

export const createHistorySeries = (): HistorySeries => ({
  loss: [],
  gradNorm: [],
  stepSize: [],
})

export const createHistoryStore = (maxLength = 300): HistoryStore => ({
  maxLength,
  series: new Map(),
})

const DEFAULT_LR = 0.01
const DEFAULT_MOMENTUM = 0.9
const DEFAULT_BETA1 = 0.9
const DEFAULT_BETA2 = 0.999
const DEFAULT_EPSILON = 1e-8
const DEFAULT_WEIGHT_DECAY = 0.01
const DEFAULT_NOISE = 0.1
const DEFAULT_BATCH_SIZE = 32

export const defaultHyperParams: HyperParams = {
  lr: DEFAULT_LR,
  momentum: DEFAULT_MOMENTUM,
  beta1: DEFAULT_BETA1,
  beta2: DEFAULT_BETA2,
  epsilon: DEFAULT_EPSILON,
  weightDecay: DEFAULT_WEIGHT_DECAY,
  noise: DEFAULT_NOISE,
  batchSize: DEFAULT_BATCH_SIZE,
}
