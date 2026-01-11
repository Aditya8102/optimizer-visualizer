import { useEffect, useRef, type MutableRefObject } from 'react'
import type { HistoryStore, OptimizerInstance } from '../types/optimizer'

interface LiveStatusGraphsProps {
  instances: OptimizerInstance[]
  instancesRef: MutableRefObject<OptimizerInstance[]>
  historyRef: MutableRefObject<HistoryStore>
}

const EPSILON = 1e-8
const CHART_PADDING = { left: 42, right: 12, top: 22, bottom: 18 }
const CHART_INSET = { x: 8, y: 6 }
const CHART_RADIUS = 10
const CHART_LABEL_OFFSET = 16
const CHART_FRAME_FILL = 'rgba(255,255,255,0.65)'
const CHART_FRAME_STROKE = 'rgba(28,34,48,0.12)'
const CHART_GRID_STROKE = 'rgba(28,34,48,0.08)'
const CHART_GRID_DASH = [4, 6] as const
const CHART_LABEL_COLOR = '#1c2230'
const CHART_LABEL_FONT = '12px "IBM Plex Sans", sans-serif'
const SERIES_LINE_WIDTH = 2
const GRID_LINE_COUNT = 3

const METRICS = [
  {
    key: 'loss',
    label: 'Loss vs Step',
  },
  {
    key: 'gradNorm',
    label: '|grad| vs Step',
  },
  {
    key: 'stepSize',
    label: 'Step Size vs Step',
  },
] as const

export const LiveStatusGraphs = ({
  instances,
  instancesRef,
  historyRef,
}: LiveStatusGraphsProps) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const sizeRef = useRef({ width: 0, height: 0, dpr: 1 })
  const activeCount = instances.filter((instance) => instance.visible).length

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const observer = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect
        const dpr = window.devicePixelRatio || 1
        canvas.width = Math.floor(width * dpr)
        canvas.height = Math.floor(height * dpr)
        sizeRef.current = { width, height, dpr }
      }
    })

    observer.observe(canvas)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    let raf = 0

    const draw = () => {
      const canvas = canvasRef.current
      const { width, height, dpr } = sizeRef.current
      if (!canvas || width === 0 || height === 0) {
        raf = requestAnimationFrame(draw)
        return
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) {
        raf = requestAnimationFrame(draw)
        return
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, width, height)

      const chartHeight = height / METRICS.length
      METRICS.forEach((metric, index) => {
        const top = index * chartHeight
        drawChart(ctx, top, chartHeight, metric.key, metric.label)
      })

      raf = requestAnimationFrame(draw)
    }

    const drawChart = (
      ctx: CanvasRenderingContext2D,
      top: number,
      height: number,
      key: 'loss' | 'gradNorm' | 'stepSize',
      label: string
    ) => {
      const innerWidth = Math.max(
        0,
        sizeRef.current.width - CHART_PADDING.left - CHART_PADDING.right
      )
      const innerHeight = Math.max(
        0,
        height - CHART_PADDING.top - CHART_PADDING.bottom
      )

      ctx.save()
      ctx.fillStyle = CHART_FRAME_FILL
      ctx.strokeStyle = CHART_FRAME_STROKE
      ctx.lineWidth = 1
      ctx.beginPath()
      if (ctx.roundRect) {
        ctx.roundRect(
          CHART_INSET.x,
          top + CHART_INSET.y,
          sizeRef.current.width - CHART_INSET.x * 2,
          height - CHART_INSET.y * 2,
          CHART_RADIUS
        )
      } else {
        ctx.rect(
          CHART_INSET.x,
          top + CHART_INSET.y,
          sizeRef.current.width - CHART_INSET.x * 2,
          height - CHART_INSET.y * 2
        )
      }
      ctx.fill()
      ctx.stroke()
      ctx.restore()

      ctx.save()
      ctx.fillStyle = CHART_LABEL_COLOR
      ctx.font = CHART_LABEL_FONT
      ctx.fillText(label, CHART_PADDING.left, top + CHART_LABEL_OFFSET)
      ctx.restore()

      const visibleInstances = instancesRef.current.filter((item) => item.visible)
      let min = Number.POSITIVE_INFINITY
      let max = Number.NEGATIVE_INFINITY

      visibleInstances.forEach((instance) => {
        const series = historyRef.current.series.get(instance.id)
        const values = series ? series[key] : []
        values.forEach((value) => {
          if (value < min) min = value
          if (value > max) max = value
        })
      })

      if (!Number.isFinite(min) || !Number.isFinite(max)) {
        min = 0
        max = 1
      }
      if (Math.abs(max - min) < EPSILON) {
        max = min + 1
      }

      const yScale = innerHeight / (max - min)
      const xScale = (length: number) =>
        length <= 1 ? 0 : innerWidth / (length - 1)

      ctx.save()
      ctx.strokeStyle = CHART_GRID_STROKE
      ctx.lineWidth = 1
      ctx.setLineDash(CHART_GRID_DASH)
      for (let i = 0; i < GRID_LINE_COUNT; i += 1) {
        const y = top + CHART_PADDING.top + (innerHeight / 2) * i
        ctx.beginPath()
        ctx.moveTo(CHART_PADDING.left, y)
        ctx.lineTo(CHART_PADDING.left + innerWidth, y)
        ctx.stroke()
      }
      ctx.restore()

      visibleInstances.forEach((instance) => {
        const series = historyRef.current.series.get(instance.id)
        if (!series) return
        const values = series[key]
        if (values.length < 2) return
        const dx = xScale(values.length)

        ctx.save()
        ctx.strokeStyle = instance.color
        ctx.lineWidth = SERIES_LINE_WIDTH
        ctx.beginPath()
        values.forEach((value, idx) => {
          const x = CHART_PADDING.left + idx * dx
          const y = top + CHART_PADDING.top + (max - value) * yScale
          if (idx === 0) ctx.moveTo(x, y)
          else ctx.lineTo(x, y)
        })
        ctx.stroke()
        ctx.restore()
      })
    }

    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [historyRef, instancesRef])

  return (
    <div className="live-graphs">
      <div className="panel-header graph-header">
        <div>
          <h3>Live Status Graphs</h3>
          <p className="muted">Active instances: {activeCount}</p>
        </div>
      </div>
      <canvas ref={canvasRef} className="graph-canvas" />
    </div>
  )
}
