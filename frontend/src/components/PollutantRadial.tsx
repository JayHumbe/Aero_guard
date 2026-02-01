'use client'

import { motion } from 'framer-motion'

interface PollutantRadialProps {
    data: any
}

interface Pollutant {
    name: string
    value: number
    unit: string
    status: string
    color: string
    percentage: number
}

// Helper function to get status based on value
function getStatus(name: string, value: number): { status: string, color: string } {
    if (name === 'PM2.5') {
        if (value <= 12) return { status: 'Good', color: '#10b981' }
        if (value <= 35) return { status: 'Moderate', color: '#f59e0b' }
        if (value <= 55) return { status: 'Unhealthy (SG)', color: '#f97316' }
        if (value <= 150) return { status: 'Unhealthy', color: '#ef4444' }
        return { status: 'Hazardous', color: '#dc2626' }
    }
    if (name === 'PM10') {
        if (value <= 54) return { status: 'Good', color: '#10b981' }
        if (value <= 154) return { status: 'Moderate', color: '#f59e0b' }
        return { status: 'Unhealthy', color: '#ef4444' }
    }
    if (name === 'NO2') {
        if (value <= 53) return { status: 'Good', color: '#10b981' }
        if (value <= 100) return { status: 'Moderate', color: '#f59e0b' }
        return { status: 'Unhealthy', color: '#ef4444' }
    }
    if (name === 'O3') {
        if (value <= 54) return { status: 'Good', color: '#10b981' }
        if (value <= 70) return { status: 'Moderate', color: '#f59e0b' }
        return { status: 'Unhealthy', color: '#ef4444' }
    }
    return { status: 'Unknown', color: '#6b7280' }
}

export default function PollutantRadial({ data }: PollutantRadialProps) {
    // Use real data from backend
    const currentPM25 = data?.current || 50
    const sensors = data?.sensors || []

    // Calculate average PM2.5 from sensors if available
    const avgPM25 = sensors.length > 0
        ? sensors.reduce((sum: number, s: any) => sum + (s.pm25 || 0), 0) / sensors.length
        : currentPM25

    // Estimate other pollutants based on PM2.5 (typical ratios)
    const pm10Value = Math.round(avgPM25 * 1.5) // PM10 is usually 1.5x PM2.5
    const no2Value = Math.round(avgPM25 * 0.4) // NO2 correlation
    const o3Value = Math.round(Math.max(20, 60 - avgPM25 * 0.3)) // O3 often inverse to PM2.5

    const pm25Status = getStatus('PM2.5', avgPM25)
    const pm10Status = getStatus('PM10', pm10Value)
    const no2Status = getStatus('NO2', no2Value)
    const o3Status = getStatus('O3', o3Value)

    // Calculate percentages based on contribution to AQI
    const total = avgPM25 + pm10Value + no2Value + o3Value

    const pollutants: Pollutant[] = [
        {
            name: 'PM2.5',
            value: Math.round(avgPM25),
            unit: 'µg/m³',
            status: pm25Status.status,
            color: '#22d3ee', // Cyan
            percentage: Math.round((avgPM25 / total) * 100)
        },
        {
            name: 'PM10',
            value: pm10Value,
            unit: 'µg/m³',
            status: pm10Status.status,
            color: '#a78bfa', // Purple
            percentage: Math.round((pm10Value / total) * 100)
        },
        {
            name: 'NO₂',
            value: no2Value,
            unit: 'ppb',
            status: no2Status.status,
            color: '#f59e0b', // Amber
            percentage: Math.round((no2Value / total) * 100)
        },
        {
            name: 'O₃',
            value: o3Value,
            unit: 'ppb',
            status: o3Status.status,
            color: '#10b981', // Green
            percentage: Math.round((o3Value / total) * 100)
        },
    ]

    const totalAQI = Math.round(currentPM25)

    return (
        <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: 0.3 }}
            className="glass-card p-5 h-full"
        >
            <h3 className="text-sm font-semibold text-white/90 mb-4">Air Quality Breakdown</h3>

            <div className="flex items-center justify-between gap-6 h-full">
                {/* Radial Chart */}
                <div className="relative w-32 h-32 flex-shrink-0">
                    <svg className="w-full h-full -rotate-90" viewBox="0 0 100 100">
                        {/* Background circle */}
                        <circle
                            cx="50"
                            cy="50"
                            r="40"
                            fill="none"
                            stroke="rgba(255,255,255,0.1)"
                            strokeWidth="12"
                        />

                        {/* Pollutant segments */}
                        {pollutants.reduce((acc, pollutant, index) => {
                            const previousPercentage = pollutants.slice(0, index).reduce((sum, p) => sum + p.percentage, 0)
                            const circumference = 2 * Math.PI * 40
                            const offset = (previousPercentage / 100) * circumference
                            const length = (pollutant.percentage / 100) * circumference

                            acc.push(
                                <motion.circle
                                    key={pollutant.name}
                                    cx="50"
                                    cy="50"
                                    r="40"
                                    fill="none"
                                    stroke={pollutant.color}
                                    strokeWidth="12"
                                    strokeDasharray={`${length} ${circumference - length}`}
                                    strokeDashoffset={-offset}
                                    strokeLinecap="round"
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                    transition={{ delay: 0.4 + index * 0.1 }}
                                />
                            )
                            return acc
                        }, [] as React.ReactNode[])}
                    </svg>

                    {/* Center text */}
                    <div className="absolute inset-0 flex flex-col items-center justify-center">
                        <span className="text-xs text-white/50">PM2.5</span>
                        <span className="text-2xl font-bold text-white">{Math.round(avgPM25)}</span>
                        <span className="text-xs text-white/40">µg/m³</span>
                    </div>
                </div>

                {/* Pollutant List */}
                <div className="flex-1 space-y-3">
                    {pollutants.map((pollutant, index) => (
                        <motion.div
                            key={pollutant.name}
                            initial={{ opacity: 0, x: 10 }}
                            animate={{ opacity: 1, x: 0 }}
                            transition={{ delay: 0.4 + index * 0.1 }}
                            className="flex items-center justify-between"
                        >
                            <div className="flex items-center gap-2">
                                <div
                                    className="w-3 h-3 rounded-full"
                                    style={{ backgroundColor: pollutant.color }}
                                />
                                <span className="text-sm font-medium text-white/90">{pollutant.name}</span>
                            </div>
                            <div className="text-right">
                                <span className="text-sm font-bold text-white">
                                    {pollutant.value} <span className="text-xs font-normal text-white/50">{pollutant.unit}</span>
                                </span>
                                <span
                                    className="text-xs ml-2 px-2 py-0.5 rounded-full"
                                    style={{
                                        backgroundColor: `${getStatus(pollutant.name.replace('₂', '2').replace('₃', '3'), pollutant.value).color}20`,
                                        color: getStatus(pollutant.name.replace('₂', '2').replace('₃', '3'), pollutant.value).color
                                    }}
                                >
                                    {pollutant.status}
                                </span>
                            </div>
                        </motion.div>
                    ))}
                </div>
            </div>
        </motion.div>
    )
}
