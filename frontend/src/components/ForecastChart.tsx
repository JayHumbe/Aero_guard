'use client'

import { motion } from 'framer-motion'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Area, AreaChart } from 'recharts'

interface ForecastChartProps {
  data: any
}

export default function ForecastChart({ data }: ForecastChartProps) {
  const chartData = data?.forecast || [
    { time: 'Now', pm25: 75, forecast: null },
    { time: '+1h', pm25: null, forecast: 78 },
    { time: '+2h', pm25: null, forecast: 82 },
    { time: '+3h', pm25: null, forecast: 85 },
    { time: '+4h', pm25: null, forecast: 83 },
    { time: '+5h', pm25: null, forecast: 80 },
    { time: '+6h', pm25: null, forecast: 77 },
  ]

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.2 }}
      className="glass rounded-3xl p-6 md:p-8"
    >
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-2xl font-bold">6-Hour Forecast</h2>
          <p className="text-sm text-slate-600 mt-1">PM2.5 Concentration Prediction</p>
        </div>
        <div className="flex gap-4 text-sm">
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 rounded-full bg-primary" />
            <span>Historical</span>
          </div>
          <div className="flex items-center gap-2">
            <div className="w-3 h-3 rounded-full bg-secondary" />
            <span>Forecast</span>
          </div>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={300}>
        <AreaChart data={chartData}>
          <defs>
            <linearGradient id="colorPm25" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#0ea5e9" stopOpacity={0.3}/>
              <stop offset="95%" stopColor="#0ea5e9" stopOpacity={0}/>
            </linearGradient>
            <linearGradient id="colorForecast" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#06b6d4" stopOpacity={0.3}/>
              <stop offset="95%" stopColor="#06b6d4" stopOpacity={0}/>
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="time" stroke="#64748b" />
          <YAxis stroke="#64748b" />
          <Tooltip
            contentStyle={{
              backgroundColor: 'rgba(255, 255, 255, 0.9)',
              border: 'none',
              borderRadius: '12px',
              boxShadow: '0 4px 6px rgba(0, 0, 0, 0.1)',
            }}
          />
          <Area
            type="monotone"
            dataKey="pm25"
            stroke="#0ea5e9"
            strokeWidth={3}
            fill="url(#colorPm25)"
            animationDuration={1000}
          />
          <Area
            type="monotone"
            dataKey="forecast"
            stroke="#06b6d4"
            strokeWidth={3}
            strokeDasharray="5 5"
            fill="url(#colorForecast)"
            animationDuration={1000}
          />
        </AreaChart>
      </ResponsiveContainer>
    </motion.div>
  )
}
