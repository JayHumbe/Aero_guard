'use client'

import { motion } from 'framer-motion'
import { Sun, Cloud, CloudRain, CloudSun, Moon } from 'lucide-react'

interface ForecastTimelineProps {
    data: any
}

interface ForecastItem {
    time: string
    aqi: number
    status: string
    color: string
    icon: any
}

export default function ForecastTimeline({ data }: ForecastTimelineProps) {
    const forecastData: ForecastItem[] = data?.hourlyForecast || generateDefaultForecast()

    return (
        <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5, delay: 0.2 }}
            className="glass-card p-5 h-full flex flex-col"
        >
            {/* Header */}
            <div className="mb-4">
                <h3 className="text-sm font-semibold text-white/90">Air quality forecast for</h3>
                <p className="text-xs text-white/50">the next 12 hours</p>
            </div>

            {/* Timeline */}
            <div className="flex-1 overflow-y-auto custom-scrollbar space-y-1 pr-2">
                {forecastData.map((item, index) => (
                    <motion.div
                        key={item.time}
                        initial={{ opacity: 0, x: 10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: 0.3 + index * 0.05 }}
                        className="flex items-center gap-3 py-2 group"
                    >
                        {/* Time */}
                        <span className="text-xs text-white/50 w-12 flex-shrink-0">{item.time}</span>

                        {/* Weather Icon */}
                        <div className="w-6 h-6 flex items-center justify-center flex-shrink-0">
                            <item.icon className="w-4 h-4 text-white/40" />
                        </div>

                        {/* Timeline Dot */}
                        <div className="relative flex-shrink-0">
                            <motion.div
                                className="w-3 h-3 rounded-full"
                                style={{
                                    backgroundColor: item.color,
                                    boxShadow: `0 0 10px ${item.color}80`
                                }}
                                whileHover={{ scale: 1.3 }}
                            />
                            {/* Connecting line */}
                            {index < forecastData.length - 1 && (
                                <div
                                    className="absolute top-3 left-1/2 w-0.5 h-6 -translate-x-1/2"
                                    style={{
                                        background: `linear-gradient(to bottom, ${item.color}60, ${forecastData[index + 1]?.color}60)`
                                    }}
                                />
                            )}
                        </div>

                        {/* AQI Value */}
                        <div className="flex-1 flex items-center justify-between">
                            <span className="text-sm font-semibold text-white">{item.aqi}</span>
                            <span
                                className="text-xs px-2 py-0.5 rounded-full"
                                style={{
                                    backgroundColor: `${item.color}20`,
                                    color: item.color
                                }}
                            >
                                ({item.status})
                            </span>
                        </div>
                    </motion.div>
                ))}
            </div>
        </motion.div>
    )
}

function generateDefaultForecast(): ForecastItem[] {
    const now = new Date()
    const forecasts: ForecastItem[] = []

    const baseAQIs = [42, 45, 48, 55, 60, 58, 50, 47, 42, 40, 38, 35]
    const icons = [Sun, Sun, CloudSun, CloudSun, Cloud, Cloud, CloudSun, CloudSun, Sun, Moon, Moon, Moon]

    for (let i = 0; i < 12; i++) {
        const hour = new Date(now.getTime() + i * 60 * 60 * 1000)
        const aqi = baseAQIs[i]
        const status = getStatus(aqi)

        forecasts.push({
            time: i === 0 ? 'Now' : formatTime(hour),
            aqi,
            status: status.label,
            color: status.color,
            icon: icons[i],
        })
    }

    return forecasts
}

function formatTime(date: Date): string {
    const hours = date.getHours()
    const ampm = hours >= 12 ? 'PM' : 'AM'
    const hour12 = hours % 12 || 12
    return `${hour12} ${ampm}`
}

function getStatus(aqi: number): { label: string; color: string } {
    if (aqi <= 50) return { label: 'Good', color: '#10b981' }
    if (aqi <= 100) return { label: 'Moderate', color: '#f59e0b' }
    if (aqi <= 150) return { label: 'Unhealthy', color: '#f97316' }
    return { label: 'Poor', color: '#ef4444' }
}
