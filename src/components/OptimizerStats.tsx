import type { OptimizerInstance, OptimizerRuntimeStats } from '../types/optimizer'
import { optimizerCatalog } from '../optimizers/catalog'

interface OptimizerStatsProps {
  stats: OptimizerRuntimeStats[]
  instances: OptimizerInstance[]
}

const SCIENTIFIC_THRESHOLD = 1e-3
const SCIENTIFIC_DIGITS = 2
const DEFAULT_DECIMALS = 3

const formatValue = (value: number) => {
  const abs = Math.abs(value)
  if (abs !== 0 && abs < SCIENTIFIC_THRESHOLD) {
    return value.toExponential(SCIENTIFIC_DIGITS)
  }
  return value.toFixed(DEFAULT_DECIMALS)
}

export const OptimizerStats = ({ stats, instances }: OptimizerStatsProps) => {
  const statsMap = new Map(stats.map((item) => [item.id, item]))

  return (
    <div className="stats-panel">
      <h2>Live Stats</h2>
      <div className="stats-grid">
        {instances.map((instance) => {
          const item = statsMap.get(instance.id)
          const definition = optimizerCatalog[instance.baseOptimizer]
          if (!item) {
            return (
              <div className="stats-card" key={instance.id}>
                <header>
                  <span
                    className="color-dot"
                    style={{ background: instance.color }}
                  />
                  <h4>{instance.label}</h4>
                </header>
                <p className="muted">
                  Awaiting simulation ({definition.name})
                </p>
              </div>
            )
          }

          return (
            <div className="stats-card" key={instance.id}>
              <header>
                <span
                  className="color-dot"
                  style={{ background: instance.color }}
                />
                <h4>{instance.label}</h4>
                {!instance.visible && <span className="pill">Hidden</span>}
              </header>
              <div className="stats-row">
                <span>Position</span>
                <span>
                  ({formatValue(item.position.x)}, {formatValue(item.position.y)})
                </span>
              </div>
              <div className="stats-row">
                <span>Loss</span>
                <span>{formatValue(item.loss)}</span>
              </div>
              <div className="stats-row">
                <span>Grad</span>
                <span>
                  ({formatValue(item.grad.gx)}, {formatValue(item.grad.gy)})
                </span>
              </div>

              {item.velocity && (
                <div className="stats-row">
                  <span>Momentum v</span>
                  <span>
                    ({formatValue(item.velocity.vx)}, {formatValue(item.velocity.vy)})
                  </span>
                </div>
              )}

              {item.acc && (
                <div className="stats-row">
                  <span>Accum</span>
                  <span>
                    ({formatValue(item.acc.x)}, {formatValue(item.acc.y)})
                  </span>
                </div>
              )}

              {item.m && (
                <div className="stats-row">
                  <span>m</span>
                  <span>
                    ({formatValue(item.m.x)}, {formatValue(item.m.y)})
                  </span>
                </div>
              )}

              {item.v && (
                <div className="stats-row">
                  <span>v</span>
                  <span>
                    ({formatValue(item.v.x)}, {formatValue(item.v.y)})
                  </span>
                </div>
              )}

              {item.mHat && (
                <div className="stats-row">
                  <span>m-hat</span>
                  <span>
                    ({formatValue(item.mHat.x)}, {formatValue(item.mHat.y)})
                  </span>
                </div>
              )}

              {item.vHat && (
                <div className="stats-row">
                  <span>v-hat</span>
                  <span>
                    ({formatValue(item.vHat.x)}, {formatValue(item.vHat.y)})
                  </span>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
