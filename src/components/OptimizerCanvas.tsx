import { useEffect, useRef, type MutableRefObject } from 'react'
import type { Landscape } from '../landscape/loss'
import { getDefaultStartPoint, lossAt, sampleLossRange } from '../landscape/loss'
import { gradientAt } from '../landscape/gradients'
import {
  createBaseState,
  createHistorySeries,
  type HistoryStore,
  type OptimizerInstance,
  type OptimizerRuntimeStats,
  type OptimizerState,
} from '../types/optimizer'
import { optimizerCatalog } from '../optimizers/catalog'

interface OptimizerCanvasProps {
  landscape: Landscape
  instancesRef: MutableRefObject<OptimizerInstance[]>
  instancesVersion: number
  isPlaying: boolean
  speed: number
  stepSignal: number
  resetSignal: number
  showContours: boolean
  historyRef: MutableRefObject<HistoryStore>
  onStatsUpdate: (stats: OptimizerRuntimeStats[]) => void
}

const TRAIL_MAX_POINTS = 300
const STATS_INTERVAL_MS = 200
const EPSILON = 1e-8
const HEATMAP_MIN_RESOLUTION = 220
const HEATMAP_RESOLUTION_SCALE = 0.6
const HEATMAP_SAMPLE_RESOLUTION = 140
const CONTOUR_GRID_SIZE = 70
const CONTOUR_LEVELS = 10
const CONTOUR_SAMPLE_RESOLUTION = 120
const CONTOUR_LINE_DASH = [3, 6] as const
const CONTOUR_STROKE = 'rgba(255,255,255,0.15)'
const CONTOUR_LINE_WIDTH = 1
const TRAIL_LINE_WIDTH = 2
const TRAIL_POINT_RADIUS = 5
const TRAIL_POINT_STROKE = '#0f141f'
const TRAIL_POINT_STROKE_WIDTH = 2
const GRADIENT_ARROW_COLOR = 'rgba(15,20,31,0.8)'
const GRADIENT_ARROW_LENGTH = 18
const GRADIENT_SAMPLE_DISTANCE = 0.4
const LOOKAHEAD_MIN_DISTANCE = 2
const MOMENTUM_VECTOR_SCALE = 0.25
const HOVER_DETECTION_RADIUS = 10
const ARROW_LINE_WIDTH = 1.5
const ARROW_HEAD_LENGTH = 6
const ARROW_DASH = [4, 4] as const
const ARROW_HEAD_ANGLE = Math.PI / 6
const FULL_CIRCLE = Math.PI * 2
const SCALE_SCIENTIFIC_THRESHOLD = 0.01
const MIN_SPEED = 0.1
const MAX_STEPS_PER_FRAME = 6

const HEATMAP_PALETTE = [
  { stop: 0, color: [11, 16, 35] },
  { stop: 0.3, color: [20, 87, 122] },
  { stop: 0.55, color: [52, 149, 124] },
  { stop: 0.75, color: [219, 180, 75] },
  { stop: 1, color: [219, 82, 65] },
]

const lerp = (a: number, b: number, t: number) => a + (b - a) * t

const colorFromNormalized = (t: number): [number, number, number] => {
  const clamped = Math.min(1, Math.max(0, t))
  for (let i = 0; i < HEATMAP_PALETTE.length - 1; i += 1) {
    const left = HEATMAP_PALETTE[i]
    const right = HEATMAP_PALETTE[i + 1]
    if (clamped >= left.stop && clamped <= right.stop) {
      const localT = (clamped - left.stop) / (right.stop - left.stop)
      return [
        Math.round(lerp(left.color[0], right.color[0], localT)),
        Math.round(lerp(left.color[1], right.color[1], localT)),
        Math.round(lerp(left.color[2], right.color[2], localT)),
      ]
    }
  }
  return HEATMAP_PALETTE[HEATMAP_PALETTE.length - 1].color as [
    number,
    number,
    number,
  ]
}

const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value))

type CanvasSize = { width: number; height: number; dpr: number }

export const OptimizerCanvas = ({
  landscape,
  instancesRef,
  instancesVersion,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  showContours,
  historyRef,
  onStatsUpdate,
}: OptimizerCanvasProps) => {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const heatmapRef = useRef<HTMLCanvasElement | null>(null)
  const scaleMaxRef = useRef<HTMLElement | null>(null)
  const scaleMinRef = useRef<HTMLElement | null>(null)
  const tooltipRef = useRef<HTMLDivElement | null>(null)
  const contoursRef = useRef<Array<[number, number, number, number]>>([])
  const sizeRef = useRef<CanvasSize>({ width: 0, height: 0, dpr: 1 })
  const landscapeRef = useRef(landscape)
  const playingRef = useRef(isPlaying)
  const speedRef = useRef(speed)
  const stepSignalRef = useRef(stepSignal)
  const showContoursRef = useRef(showContours)
  const lastStatsRef = useRef(0)

  const runtimeRef = useRef({
    trails: new Map<string, Array<{ x: number; y: number }>>(),
    grads: new Map<string, { gx: number; gy: number }>(),
  })

  useEffect(() => {
    landscapeRef.current = landscape
  }, [landscape])

  useEffect(() => {
    playingRef.current = isPlaying
  }, [isPlaying])

  useEffect(() => {
    speedRef.current = speed
  }, [speed])

  useEffect(() => {
    showContoursRef.current = showContours
  }, [showContours])

  const toCanvas = (x: number, y: number) => {
    const { width, height } = sizeRef.current
    const { minX, maxX, minY, maxY } = landscapeRef.current.domain
    const nx = (x - minX) / (maxX - minX)
    const ny = (y - minY) / (maxY - minY)
    return {
      cx: nx * width,
      cy: height - ny * height,
    }
  }

  const toWorld = (nx: number, ny: number) => {
    const { minX, maxX, minY, maxY } = landscapeRef.current.domain
    const x = minX + nx * (maxX - minX)
    const y = minY + ny * (maxY - minY)
    return { x, y }
  }

  const computeLookahead = (
    definition: (typeof optimizerCatalog)[keyof typeof optimizerCatalog],
    state: OptimizerState,
    params: OptimizerInstance['hyperparams']
  ): { x: number; y: number } => {
    if (!definition.usesLookahead) {
      return { x: state.x, y: state.y }
    }

    if (definition.lookaheadMode === 'nag') {
      return {
        x: state.x - params.lr * params.momentum * state.vx,
        y: state.y - params.lr * params.momentum * state.vy,
      }
    }

    const denomX = Math.sqrt(state.vHatX) + params.epsilon
    const denomY = Math.sqrt(state.vHatY) + params.epsilon

    return {
      x: state.x - params.lr * params.beta1 * (state.mHatX / denomX),
      y: state.y - params.lr * params.beta1 * (state.mHatY / denomY),
    }
  }

  const clampState = (state: OptimizerState): OptimizerState => {
    const { minX, maxX, minY, maxY } = landscapeRef.current.domain
    const x = clamp(state.x, minX, maxX)
    const y = clamp(state.y, minY, maxY)
    return x === state.x && y === state.y ? state : { ...state, x, y }
  }

  const getStartPoint = () => {
    return getDefaultStartPoint(landscapeRef.current)
  }

  const seedInstance = (instance: OptimizerInstance, state: OptimizerState) => {
    const grad = gradientAt(state.x, state.y, landscapeRef.current)
    runtimeRef.current.grads.set(instance.id, grad)
    const history = createHistorySeries()
    history.loss.push(lossAt(state.x, state.y, landscapeRef.current))
    history.gradNorm.push(Math.hypot(grad.gx, grad.gy))
    history.stepSize.push(0)
    historyRef.current.series.set(instance.id, history)
  }

  const initRuntime = () => {
    const start = getStartPoint()
    const trails = runtimeRef.current.trails
    const grads = runtimeRef.current.grads
    const historySeries = historyRef.current.series

    trails.clear()
    grads.clear()
    historySeries.clear()

    instancesRef.current.forEach((instance) => {
      const state = createBaseState(start.x, start.y)
      instance.state = state
      trails.set(instance.id, [{ x: state.x, y: state.y }])
      seedInstance(instance, state)
    })
  }

  const syncInstances = () => {
    const start = getStartPoint()
    const trails = runtimeRef.current.trails
    const grads = runtimeRef.current.grads
    const historySeries = historyRef.current.series
    const activeIds = new Set(instancesRef.current.map((instance) => instance.id))

    Array.from(trails.keys()).forEach((id) => {
      if (!activeIds.has(id)) {
        trails.delete(id)
        grads.delete(id)
        historySeries.delete(id)
      }
    })

    instancesRef.current.forEach((instance) => {
      if (!trails.has(instance.id)) {
        const state = createBaseState(start.x, start.y)
        instance.state = state
        trails.set(instance.id, [{ x: state.x, y: state.y }])
        seedInstance(instance, state)
      }
    })
  }


  const formatScaleValue = (value: number) => {
    const abs = Math.abs(value)
    if (abs !== 0 && abs < SCALE_SCIENTIFIC_THRESHOLD) {
      return value.toExponential(2)
    }
    return value.toFixed(2)
  }

  const generateHeatmap = () => {
    const { width, height } = sizeRef.current
    if (width === 0 || height === 0) return

    const resolution = Math.max(
      HEATMAP_MIN_RESOLUTION,
      Math.floor(Math.min(width, height) * HEATMAP_RESOLUTION_SCALE)
    )
    const offscreen = document.createElement('canvas')
    offscreen.width = resolution
    offscreen.height = resolution
    const ctx = offscreen.getContext('2d')
    if (!ctx) return

    const range = sampleLossRange(landscapeRef.current, HEATMAP_SAMPLE_RESOLUTION)
    if (scaleMaxRef.current) {
      scaleMaxRef.current.textContent = formatScaleValue(range.max)
    }
    if (scaleMinRef.current) {
      scaleMinRef.current.textContent = formatScaleValue(range.min)
    }
    const imageData = ctx.createImageData(resolution, resolution)
    const data = imageData.data

    for (let y = 0; y < resolution; y += 1) {
      for (let x = 0; x < resolution; x += 1) {
        const nx = x / (resolution - 1)
        const ny = y / (resolution - 1)
        const world = toWorld(nx, 1 - ny)
        const value = lossAt(world.x, world.y, landscapeRef.current)
        const normalized = (value - range.min) / (range.max - range.min)
        const [r, g, b] = colorFromNormalized(normalized)
        const index = (y * resolution + x) * 4
        data[index] = r
        data[index + 1] = g
        data[index + 2] = b
        data[index + 3] = 255
      }
    }

    ctx.putImageData(imageData, 0, 0)
    heatmapRef.current = offscreen
    contoursRef.current = buildContours(landscapeRef.current)
  }

  const buildContours = (landscapeData: Landscape) => {
    const contourSegments: Array<[number, number, number, number]> = []
    const grid = CONTOUR_GRID_SIZE
    const values: number[][] = []
    const { min, max } = sampleLossRange(landscapeData, CONTOUR_SAMPLE_RESOLUTION)

    for (let y = 0; y < grid; y += 1) {
      values[y] = []
      const ny = y / (grid - 1)
      for (let x = 0; x < grid; x += 1) {
        const nx = x / (grid - 1)
        const world = toWorld(nx, 1 - ny)
        values[y][x] = lossAt(world.x, world.y, landscapeData)
      }
    }

    const levels = CONTOUR_LEVELS
    for (let l = 1; l < levels; l += 1) {
      const level = min + (l / levels) * (max - min)
      for (let y = 0; y < grid - 1; y += 1) {
        for (let x = 0; x < grid - 1; x += 1) {
          const v0 = values[y][x]
          const v1 = values[y][x + 1]
          const v2 = values[y + 1][x + 1]
          const v3 = values[y + 1][x]

          const idx =
            (v0 > level ? 1 : 0) |
            (v1 > level ? 2 : 0) |
            (v2 > level ? 4 : 0) |
            (v3 > level ? 8 : 0)

          if (idx === 0 || idx === 15) continue

          const x0 = x / (grid - 1)
          const x1 = (x + 1) / (grid - 1)
          const y0 = y / (grid - 1)
          const y1 = (y + 1) / (grid - 1)

          const edgePoint = (edge: number) => {
            switch (edge) {
              case 0: {
                const t = (level - v0) / (v1 - v0 + EPSILON)
                return [lerp(x0, x1, t), y0]
              }
              case 1: {
                const t = (level - v1) / (v2 - v1 + EPSILON)
                return [x1, lerp(y0, y1, t)]
              }
              case 2: {
                const t = (level - v3) / (v2 - v3 + EPSILON)
                return [lerp(x0, x1, t), y1]
              }
              default: {
                const t = (level - v0) / (v3 - v0 + EPSILON)
                return [x0, lerp(y0, y1, t)]
              }
            }
          }

          const cases: Record<number, Array<[number, number]>> = {
            1: [[3, 0]],
            2: [[0, 1]],
            3: [[3, 1]],
            4: [[1, 2]],
            5: [
              [3, 0],
              [1, 2],
            ],
            6: [[0, 2]],
            7: [[3, 2]],
            8: [[2, 3]],
            9: [[0, 2]],
            10: [
              [0, 1],
              [2, 3],
            ],
            11: [[1, 2]],
            12: [[1, 3]],
            13: [[0, 1]],
            14: [[3, 0]],
          }

          const segments = cases[idx]
          if (!segments) continue
          segments.forEach(([a, b]) => {
            const [ax, ay] = edgePoint(a)
            const [bx, by] = edgePoint(b)
            contourSegments.push([ax, ay, bx, by])
          })
        }
      }
    }

    return contourSegments
  }

  const advanceOptimizers = () => {
    const trails = runtimeRef.current.trails
    const grads = runtimeRef.current.grads
    const historySeries = historyRef.current.series
    const maxHistory = historyRef.current.maxLength

    instancesRef.current.forEach((instance) => {
      const definition = optimizerCatalog[instance.baseOptimizer]
      const prevState = instance.state
      if (!prevState) return

      const lookahead = computeLookahead(
        definition,
        prevState,
        instance.hyperparams
      )
      const gradPoint =
        definition.lookaheadMode === 'nag'
          ? lookahead
          : { x: prevState.x, y: prevState.y }
      const grad = gradientAt(gradPoint.x, gradPoint.y, landscapeRef.current)
      const next = definition.optimizer.step(
        { ...prevState, lookaheadX: lookahead.x, lookaheadY: lookahead.y },
        grad,
        instance.hyperparams,
        prevState.step + 1
      )

      const clamped = clampState({
        ...next,
        lookaheadX: lookahead.x,
        lookaheadY: lookahead.y,
      })

      instance.state = clamped
      grads.set(instance.id, grad)

      const trail = trails.get(instance.id)
      if (trail) {
        trail.push({ x: clamped.x, y: clamped.y })
        if (trail.length > TRAIL_MAX_POINTS) {
          trail.shift()
        }
      }

      const history = historySeries.get(instance.id)
      if (history) {
        const stepSize = Math.hypot(clamped.x - prevState.x, clamped.y - prevState.y)
        const gradNorm = Math.hypot(grad.gx, grad.gy)
        const loss = lossAt(clamped.x, clamped.y, landscapeRef.current)
        history.loss.push(loss)
        history.gradNorm.push(gradNorm)
        history.stepSize.push(stepSize)
        if (history.loss.length > maxHistory) history.loss.shift()
        if (history.gradNorm.length > maxHistory) history.gradNorm.shift()
        if (history.stepSize.length > maxHistory) history.stepSize.shift()
      }
    })
  }

  const drawArrow = (
    ctx: CanvasRenderingContext2D,
    fromX: number,
    fromY: number,
    toX: number,
    toY: number,
    color: string,
    dashed = false
  ) => {
    ctx.save()
    ctx.strokeStyle = color
    ctx.fillStyle = color
    ctx.lineWidth = ARROW_LINE_WIDTH
    if (dashed) ctx.setLineDash(ARROW_DASH)

    ctx.beginPath()
    ctx.moveTo(fromX, fromY)
    ctx.lineTo(toX, toY)
    ctx.stroke()

    const angle = Math.atan2(toY - fromY, toX - fromX)
    const headLength = ARROW_HEAD_LENGTH
    ctx.beginPath()
    ctx.moveTo(toX, toY)
    ctx.lineTo(
      toX - headLength * Math.cos(angle - ARROW_HEAD_ANGLE),
      toY - headLength * Math.sin(angle - ARROW_HEAD_ANGLE)
    )
    ctx.lineTo(
      toX - headLength * Math.cos(angle + ARROW_HEAD_ANGLE),
      toY - headLength * Math.sin(angle + ARROW_HEAD_ANGLE)
    )
    ctx.closePath()
    ctx.fill()
    ctx.restore()
  }

  const drawFrame = () => {
    const canvas = canvasRef.current
    const heatmap = heatmapRef.current
    if (!canvas || !heatmap) return
    const { width, height, dpr } = sizeRef.current
    if (width === 0 || height === 0) return

    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, height)
    ctx.drawImage(heatmap, 0, 0, width, height)

    if (showContoursRef.current && contoursRef.current.length > 0) {
      ctx.save()
      ctx.strokeStyle = CONTOUR_STROKE
      ctx.lineWidth = CONTOUR_LINE_WIDTH
      ctx.setLineDash(CONTOUR_LINE_DASH)
      ctx.beginPath()
      contoursRef.current.forEach(([x1, y1, x2, y2]) => {
        ctx.moveTo(x1 * width, y1 * height)
        ctx.lineTo(x2 * width, y2 * height)
      })
      ctx.stroke()
      ctx.restore()
    }

    const trails = runtimeRef.current.trails
    const grads = runtimeRef.current.grads

    instancesRef.current.forEach((instance) => {
      if (!instance.visible) return
      const definition = optimizerCatalog[instance.baseOptimizer]
      const state = instance.state
      const trail = trails.get(instance.id)
      const grad = grads.get(instance.id)
      if (!state || !trail || !grad) return

      ctx.save()
      ctx.strokeStyle = instance.color
      ctx.lineWidth = TRAIL_LINE_WIDTH
      ctx.beginPath()
      trail.forEach((point, idx) => {
        const { cx, cy } = toCanvas(point.x, point.y)
        if (idx === 0) ctx.moveTo(cx, cy)
        else ctx.lineTo(cx, cy)
      })
      ctx.stroke()
      ctx.restore()

      const { cx, cy } = toCanvas(state.x, state.y)
      ctx.save()
      ctx.fillStyle = instance.color
      ctx.strokeStyle = TRAIL_POINT_STROKE
      ctx.lineWidth = TRAIL_POINT_STROKE_WIDTH
      ctx.beginPath()
      ctx.arc(cx, cy, TRAIL_POINT_RADIUS, 0, FULL_CIRCLE)
      ctx.fill()
      ctx.stroke()
      ctx.restore()

      const gradMag = Math.hypot(grad.gx, grad.gy)
      if (gradMag > 0) {
        const arrowLen = GRADIENT_ARROW_LENGTH
        const dirX = grad.gx / (gradMag + EPSILON)
        const dirY = grad.gy / (gradMag + EPSILON)
        const { cx: gx, cy: gy } = toCanvas(
          state.x + dirX * GRADIENT_SAMPLE_DISTANCE,
          state.y + dirY * GRADIENT_SAMPLE_DISTANCE
        )
        const deltaX = gx - cx
        const deltaY = gy - cy
        const deltaMag = Math.hypot(deltaX, deltaY) || 1
        const scale = arrowLen / deltaMag
        drawArrow(
          ctx,
          cx,
          cy,
          cx + deltaX * scale,
          cy + deltaY * scale,
          GRADIENT_ARROW_COLOR
        )
      }

      if (definition.usesLookahead) {
        const { cx: lx, cy: ly } = toCanvas(state.lookaheadX, state.lookaheadY)
        if (Math.hypot(lx - cx, ly - cy) > LOOKAHEAD_MIN_DISTANCE) {
          drawArrow(ctx, cx, cy, lx, ly, instance.color, true)
        }
      } else if (definition.usesMomentum) {
        const vMag = Math.hypot(state.vx, state.vy)
        if (vMag > 0) {
          const { cx: vx, cy: vy } = toCanvas(
            state.x - state.vx * MOMENTUM_VECTOR_SCALE,
            state.y - state.vy * MOMENTUM_VECTOR_SCALE
          )
          drawArrow(ctx, cx, cy, vx, vy, instance.color, true)
        }
      }
    })
  }

  const pushStats = (timestamp: number) => {
    if (timestamp - lastStatsRef.current < STATS_INTERVAL_MS) return
    lastStatsRef.current = timestamp
    const stats: OptimizerRuntimeStats[] = []

    instancesRef.current.forEach((instance) => {
      const definition = optimizerCatalog[instance.baseOptimizer]
      const state = instance.state
      if (!state) return
      const grad = runtimeRef.current.grads.get(instance.id) ?? { gx: 0, gy: 0 }
      const loss = lossAt(state.x, state.y, landscapeRef.current)

      const item: OptimizerRuntimeStats = {
        id: instance.id,
        label: instance.label,
        baseOptimizer: instance.baseOptimizer,
        color: instance.color,
        visible: instance.visible,
        position: { x: state.x, y: state.y },
        loss,
        grad,
      }

      if (definition.usesMomentum) {
        item.velocity = { vx: state.vx, vy: state.vy }
      }

      if (instance.baseOptimizer === 'adagrad') {
        item.acc = { x: state.accX, y: state.accY }
      }

      if (instance.baseOptimizer === 'rmsprop') {
        item.v = { x: state.vX, y: state.vY }
      }

      if (['adam', 'adamw', 'nadam'].includes(instance.baseOptimizer)) {
        item.m = { x: state.mX, y: state.mY }
        item.v = { x: state.vX, y: state.vY }
        item.mHat = { x: state.mHatX, y: state.mHatY }
        item.vHat = { x: state.vHatX, y: state.vHatY }
      }

      stats.push(item)
    })

    onStatsUpdate(stats)
  }

  useEffect(() => {
    initRuntime()
  }, [resetSignal, landscape])

  useEffect(() => {
    syncInstances()
  }, [instancesVersion])

  useEffect(() => {
    if (!containerRef.current || !canvasRef.current) return
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect
        const dpr = window.devicePixelRatio || 1
        const canvas = canvasRef.current
        if (!canvas) continue
        canvas.width = Math.floor(width * dpr)
        canvas.height = Math.floor(height * dpr)
        canvas.style.width = `${width}px`
        canvas.style.height = `${height}px`
        sizeRef.current = { width, height, dpr }
        generateHeatmap()
      }
    })

    observer.observe(containerRef.current)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const canvas = canvasRef.current
    const tooltip = tooltipRef.current
    if (!canvas || !tooltip) return

    const radiusSq = HOVER_DETECTION_RADIUS * HOVER_DETECTION_RADIUS

    const pickInstance = (x: number, y: number) => {
      let best: { instance: OptimizerInstance; dist: number } | null = null
      instancesRef.current.forEach((instance) => {
        if (!instance.visible) return
        const trail = runtimeRef.current.trails.get(instance.id)
        if (!trail) return
        for (let i = trail.length - 1; i >= 0; i -= 1) {
          const point = trail[i]
          const { cx, cy } = toCanvas(point.x, point.y)
          const dx = cx - x
          const dy = cy - y
          const dist = dx * dx + dy * dy
          if (dist <= radiusSq && (!best || dist < best.dist)) {
            best = { instance, dist }
          }
        }
      })
      return best?.instance ?? null
    }

    const hideTooltip = () => {
      tooltip.style.opacity = '0'
      tooltip.style.transform = 'translate(-9999px, -9999px)'
    }

    const handleMove = (event: MouseEvent) => {
      const rect = canvas.getBoundingClientRect()
      const x = event.clientX - rect.left
      const y = event.clientY - rect.top
      const instance = pickInstance(x, y)
      if (!instance) {
        hideTooltip()
        return
      }
      tooltip.textContent = instance.label
      tooltip.style.borderColor = instance.color
      tooltip.style.opacity = '1'
      tooltip.style.transform = `translate(${x + 12}px, ${y + 12}px)`
    }

    const handleLeave = () => {
      hideTooltip()
    }

    canvas.addEventListener('mousemove', handleMove)
    canvas.addEventListener('mouseleave', handleLeave)
    return () => {
      canvas.removeEventListener('mousemove', handleMove)
      canvas.removeEventListener('mouseleave', handleLeave)
    }
  }, [instancesRef])

  useEffect(() => {
    if (!canvasRef.current) return
    generateHeatmap()
    drawFrame()
  }, [landscape])

  useEffect(() => {
    if (stepSignalRef.current === stepSignal) return
    stepSignalRef.current = stepSignal
    advanceOptimizers()
    drawFrame()
  }, [stepSignal])

  useEffect(() => {
    let raf = 0
    let last = performance.now()
    let accumulator = 0

    const loop = (timestamp: number) => {
      const delta = timestamp - last
      last = timestamp
      const stepInterval = 1000 / Math.max(MIN_SPEED, speedRef.current)

      if (playingRef.current) {
        accumulator += delta
        let steps = 0
        while (accumulator >= stepInterval && steps < MAX_STEPS_PER_FRAME) {
          advanceOptimizers()
          accumulator -= stepInterval
          steps += 1
        }
      }

      drawFrame()
      pushStats(timestamp)
      raf = requestAnimationFrame(loop)
    }

    raf = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(raf)
  }, [])

  return (
    <div className="canvas-wrap" ref={containerRef}>
      <canvas ref={canvasRef} />
      <div className="canvas-tooltip" ref={tooltipRef} />
      <div className="elevation-scale">
        <span className="scale-title">Elevation</span>
        <div className="scale-body">
          <div className="scale-bar" />
          <div className="scale-labels">
            <span className="scale-label">
              max <strong ref={scaleMaxRef}>0.00</strong>
            </span>
            <span className="scale-label">
              min <strong ref={scaleMinRef}>0.00</strong>
            </span>
          </div>
        </div>
      </div>
    </div>
  )
}
