'use client'

import { motion } from 'framer-motion'

interface AQIHeroCardProps {
    data: any
}

export default function AQIHeroCard({ data }: AQIHeroCardProps) {
    const aqiValue = data?.current || 42
    const aqiStatus = getAQIStatus(aqiValue)

    return (
        <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5 }}
            className="glass-card neon-border-green p-6 h-full flex flex-col justify-between"
        >
            {/* AQI Display */}
            <div className="flex-1 flex flex-col items-center justify-center">
                {/* Breathing Ring */}
                <motion.div
                    className="relative w-40 h-40 flex items-center justify-center"
                    animate={{ scale: [1, 1.02, 1] }}
                    transition={{ duration: 3, repeat: Infinity, ease: "easeInOut" }}
                >
                    {/* Outer glow rings */}
                    <div className="absolute inset-0 rounded-full bg-gradient-to-br from-secondary-500/20 to-primary-500/20 animate-pulse" />
                    <div className="absolute inset-2 rounded-full bg-gradient-to-br from-secondary-500/10 to-primary-500/10" />

                    {/* Main circle */}
                    <div
                        className="relative w-32 h-32 rounded-full flex flex-col items-center justify-center breathing-ring"
                        style={{
                            background: `conic-gradient(from 0deg, ${aqiStatus.color} ${(aqiValue / 500) * 360}deg, rgba(255,255,255,0.1) 0deg)`,
                        }}
                    >
                        {/* Inner circle */}
                        <div className="absolute inset-2 rounded-full bg-navy-900/90 flex flex-col items-center justify-center">
                            <motion.span
                                className="text-5xl font-bold text-white"
                                initial={{ opacity: 0 }}
                                animate={{ opacity: 1 }}
                                transition={{ delay: 0.3 }}
                            >
                                {aqiValue}
                            </motion.span>
                        </div>
                    </div>
                </motion.div>

                {/* Status Label */}
                <motion.div
                    className="mt-4 text-center"
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.4 }}
                >
                    <span
                        className="text-2xl font-semibold"
                        style={{ color: aqiStatus.color }}
                    >
                        {aqiStatus.label}
                    </span>
                </motion.div>
            </div>

            {/* Footer */}
            <motion.div
                className="text-center text-xs text-white/50 mt-4"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.5 }}
            >
                Real-time AQI | Updated 1 min ago
            </motion.div>
        </motion.div>
    )
}

function getAQIStatus(aqi: number) {
    if (aqi <= 50) return { label: 'Good', color: '#10b981' }
    if (aqi <= 100) return { label: 'Moderate', color: '#f59e0b' }
    if (aqi <= 150) return { label: 'Unhealthy for Sensitive', color: '#f97316' }
    if (aqi <= 200) return { label: 'Unhealthy', color: '#ef4444' }
    if (aqi <= 300) return { label: 'Very Unhealthy', color: '#7c3aed' }
    return { label: 'Hazardous', color: '#991b1b' }
}
