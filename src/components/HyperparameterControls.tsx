import type { HyperParams, OptimizerInstance, ParamKey } from '../types/optimizer'
import { optimizerCatalog } from '../optimizers/catalog'

interface HyperparameterControlsProps {
  instances: OptimizerInstance[]
  onParamChange: (id: string, key: keyof HyperParams, value: number) => void
}

const SCIENTIFIC_THRESHOLD = 1e-3
const SCIENTIFIC_DIGITS = 1
const DEFAULT_DECIMALS = 3
const BETA_DECIMALS = 2
const NOISE_DECIMALS = 2
const WEIGHT_DECAY_DECIMALS = 3

const formatParam = (key: ParamKey, value: number) => {
  if (key === 'batchSize') return `${Math.round(value)}`
  if (key === 'beta1' || key === 'beta2' || key === 'momentum') {
    return value.toFixed(BETA_DECIMALS)
  }
  if (key === 'lr') {
    if (value < SCIENTIFIC_THRESHOLD) {
      return value.toExponential(SCIENTIFIC_DIGITS)
    }
    return value.toFixed(DEFAULT_DECIMALS)
  }
  if (key === 'weightDecay') return value.toFixed(WEIGHT_DECAY_DECIMALS)
  if (key === 'noise') return value.toFixed(NOISE_DECIMALS)
  return value.toFixed(DEFAULT_DECIMALS)
}

const clampParam = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value))

export const HyperparameterControls = ({
  instances,
  onParamChange,
}: HyperparameterControlsProps) => {
  return (
    <div className="hyperparams-panel">
      <div className="panel-header">
        <h2>Hyperparameter Controls</h2>
        <p className="muted">
          Tune each optimizer instance independently without sharing state.
        </p>
      </div>
      <div className="optimizer-grid">
        {instances.map((instance) => {
          const definition = optimizerCatalog[instance.baseOptimizer]
          return (
            <div
              className={`optimizer-card ${instance.visible ? '' : 'muted'}`}
              key={instance.id}
            >
              <div className="optimizer-head">
                <span className="color-dot" style={{ background: instance.color }} />
                <div>
                  <strong>{instance.label}</strong>
                  <p className="muted small">{definition.name}</p>
                </div>
                {!instance.visible && <span className="pill">Hidden</span>}
              </div>
              <div className="optimizer-controls">
                {definition.controls.map((control) => (
                  <label className="param-row" key={control.key}>
                    <span>{control.label}</span>
                    <input
                      className="param-input"
                      type="number"
                      step={control.key === 'batchSize' ? 1 : 'any'}
                      min={control.min}
                      max={control.max}
                      value={formatParam(control.key, instance.hyperparams[control.key])}
                      onChange={(event) => {
                        const raw = event.target.value
                        if (raw === '') return
                        const parsed = Number(raw)
                        if (Number.isNaN(parsed)) return
                        const clamped = clampParam(parsed, control.min, control.max)
                        const next =
                          control.key === 'batchSize'
                            ? Math.round(clamped)
                            : clamped
                        onParamChange(instance.id, control.key, next)
                      }}
                    />
                    <input
                      type="range"
                      min={control.min}
                      max={control.max}
                      step={control.step}
                      value={instance.hyperparams[control.key]}
                      onChange={(event) =>
                        onParamChange(
                          instance.id,
                          control.key,
                          Number(event.target.value)
                        )
                      }
                    />
                  </label>
                ))}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
