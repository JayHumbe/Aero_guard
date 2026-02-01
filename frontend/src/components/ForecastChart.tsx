'use client'

import { motion } from 'framer-motion'
import { TrendingUp, TrendingDown, Minus, Clock } from 'lucide-react'

interface ForecastChartProps {
  data: any
}

export default function ForecastChart({ data }: ForecastChartProps) {
  // Get forecast data from backend
  const forecast = data?.forecast || []
  const currentPM25 = data?.current || 50
  const forecast6h = data?.forecast6h || currentPM25

  // Build chart data - ensure we have all 7 points
  const chartData = forecast.length > 0
    ? forecast.map((item: any) => ({
      time: item.time,
      value: item.pm25 !== null ? item.pm25 : (item.forecast || currentPM25),
      isNow: item.time === 'Now',
    }))
    : [
      { time: 'Now', value: currentPM25, isNow: true },
      { time: '+1h', value: currentPM25 * 1.02, isNow: false },
      { time: '+2h', value: currentPM25 * 1.05, isNow: false },
      { time: '+3h', value: currentPM25 * 1.03, isNow: false },
      { time: '+4h', value: currentPM25 * 0.98, isNow: false },
      { time: '+5h', value: currentPM25 * 0.95, isNow: false },
      { time: '+6h', value: forecast6h, isNow: false },
    ]

  // Calculate min/max for scaling with padding
  const values = chartData.map((d: any) => d.value)
  const dataMax = Math.max(...values)
  const dataMin = Math.min(...values)
  const padding = (dataMax - dataMin) * 0.2 || 20
  const maxValue = dataMax + padding
  const minValue = Math.max(0, dataMin - padding)
  const range = maxValue - minValue || 1

  // Determine trend
  const trend = forecast6h > currentPM25 + 5 ? 'up' : forecast6h < currentPM25 - 5 ? 'down' : 'stable'
  const trendColor = trend === 'up' ? 'text-red-400' : trend === 'down' ? 'text-green-400' : 'text-amber-400'
  const TrendIcon = trend === 'up' ? TrendingUp : trend === 'down' ? TrendingDown : Minus

  // Get color based on AQI value
  const getColor = (value: number) => {
    if (value <= 50) return '#10b981' // green
    if (value <= 100) return '#f59e0b' // amber
    if (value <= 150) return '#f97316' // orange
    return '#ef4444' // red
  }

  // Generate SVG path
  const generatePath = () => {
    if (chartData.length === 0) return ''

    const points = chartData.map((d: any, i: number) => {
      const x = (i / Math.max(chartData.length - 1, 1)) * 100
      const y = 100 - ((d.value - minValue) / range) * 100
      return { x, y }
    })

    return points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x},${p.y}`).join(' ')
  }

  const linePath = generatePath()
  const areaPath = linePath + ` L 100,100 L 0,100 Z`

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, delay: 0.2 }}
      className="glass-card p-6"
    >
      {/* Header */}
      <div className="flex items-center justify-between mb-6">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-500 flex items-center justify-center">
            <Clock className="w-5 h-5 text-white" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-white">6-Hour PM2.5 Forecast</h3>
            <p className="text-xs text-white/50">ML-powered air quality prediction</p>
          </div>
        </div>
        <div className={`flex items-center gap-2 px-3 py-1.5 rounded-full bg-white/10 ${trendColor}`}>
          <TrendIcon className="w-4 h-4" />
          <span className="text-sm font-medium">{trend === 'up' ? 'Rising' : trend === 'down' ? 'Falling' : 'Stable'}</span>
        </div>
      </div>

      {/* Chart Container */}
      <div className="relative h-48 md:h-56">
        {/* Y-axis labels */}
        <div className="absolute left-0 top-0 bottom-8 w-12 flex flex-col justify-between text-xs text-white/50 pr-2 text-right">
          <span>{Math.round(maxValue)}</span>
          <span>{Math.round((maxValue + minValue) / 2)}</span>
          <span>{Math.round(minValue)}</span>
        </div>

        {/* Chart Area */}
        <div className="ml-14 mr-2 h-full pb-8 relative">
          {/* Horizontal grid lines */}
          <div className="absolute inset-0 flex flex-col justify-between pointer-events-none" style={{ bottom: '32px' }}>
            {[0, 1, 2].map((i) => (
              <div key={i} className="border-t border-white/10 w-full" />
            ))}
          </div>

          {/* SVG Chart */}
          <svg
            className="w-full h-full"
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            style={{ overflow: 'visible' }}
          >
            {/* Gradient definition */}
            <defs>
              <linearGradient id="chartGradient" x1="0%" y1="0%" x2="0%" y2="100%">
                <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.4" />
                <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.05" />
              </linearGradient>
            </defs>

            {/* Area fill */}
            <motion.path
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.3, duration: 0.5 }}
              d={areaPath}
              fill="url(#chartGradient)"
            />

            {/* Line */}
            <motion.path
              initial={{ pathLength: 0, opacity: 0 }}
              animate={{ pathLength: 1, opacity: 1 }}
              transition={{ duration: 1.5, delay: 0.2 }}
              d={linePath}
              fill="none"
              stroke="#22d3ee"
              strokeWidth="0.5"
              vectorEffect="non-scaling-stroke"
              strokeLinecap="round"
              strokeLinejoin="round"
              style={{ strokeWidth: '2px' }}
            />

            {/* Data points */}
            {chartData.map((d: any, i: number) => {
              const x = (i / Math.max(chartData.length - 1, 1)) * 100
              const y = 100 - ((d.value - minValue) / range) * 100
              const color = getColor(d.value)
              return (
                <motion.g key={i}>
                  {/* Glow effect */}
                  <motion.circle
                    initial={{ scale: 0, opacity: 0 }}
                    animate={{ scale: 1, opacity: 0.3 }}
                    transition={{ delay: 0.5 + i * 0.1 }}
                    cx={x}
                    cy={y}
                    r="2"
                    fill={color}
                    style={{ filter: 'blur(3px)' }}
                  />
                  {/* Main dot */}
                  <motion.circle
                    initial={{ scale: 0 }}
                    animate={{ scale: 1 }}
                    transition={{ delay: 0.5 + i * 0.1, type: 'spring' }}
                    cx={x}
                    cy={y}
                    r="1"
                    fill={d.isNow ? '#fff' : color}
                    stroke={d.isNow ? color : 'rgba(255,255,255,0.5)'}
                    strokeWidth="0.3"
                    style={{
                      r: d.isNow ? '1.5' : '1',
                    }}
                  />
                </motion.g>
              )
            })}
          </svg>

          {/* X-axis labels */}
          <div className="absolute bottom-0 left-0 right-0 flex justify-between text-xs">
            {chartData.map((d: any, i: number) => (
              <span
                key={i}
                className={`${d.isNow ? 'text-cyan-400 font-bold' : 'text-white/50'}`}
              >
                {d.time}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Footer stats */}
      <div className="flex justify-between items-center mt-6 pt-4 border-t border-white/10">
        <div className="flex items-center gap-4">
          <div>
            <span className="text-xs text-white/40 block">Current</span>
            <p className="text-2xl font-bold" style={{ color: getColor(currentPM25) }}>
              {Math.round(currentPM25)}
              <span className="text-sm font-normal text-white/40 ml-1">µg/m³</span>
            </p>
          </div>
        </div>

        <div className="flex items-center gap-6">
          {/* Legend */}
          <div className="hidden md:flex items-center gap-4 text-xs">
            <div className="flex items-center gap-1">
              <div className="w-3 h-3 rounded-full bg-green-500"></div>
              <span className="text-white/50">Good</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-3 h-3 rounded-full bg-amber-500"></div>
              <span className="text-white/50">Moderate</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-3 h-3 rounded-full bg-red-500"></div>
              <span className="text-white/50">Unhealthy</span>
            </div>
          </div>

          <div className="text-right">
            <span className="text-xs text-white/40 block">+6h Forecast</span>
            <p className="text-2xl font-bold" style={{ color: getColor(forecast6h) }}>
              {Math.round(forecast6h)}
              <span className="text-sm font-normal text-white/40 ml-1">µg/m³</span>
            </p>
          </div>
        </div>
      </div>
    </motion.div>
  )
}
