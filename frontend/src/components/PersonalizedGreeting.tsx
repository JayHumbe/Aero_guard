'use client'

import { motion } from 'framer-motion'
import { Sun, Moon, CloudSun, Activity, Heart, AlertTriangle, Shield, Home } from 'lucide-react'

interface PersonalizedGreetingProps {
    persona: string
    data: any
}

export default function PersonalizedGreeting({ persona, data }: PersonalizedGreetingProps) {
    const greeting = getGreeting()
    const currentAQI = data?.current || 50
    const aqiStatus = data?.aqi || 'Good'
    const activitySuggestion = getActivitySuggestion(persona, currentAQI, aqiStatus)
    const activities = getActivityBadges(currentAQI, persona)

    return (
        <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="glass-card p-5 h-full"
        >
            <div className="flex items-start gap-3">
                {/* Greeting Icon */}
                <motion.div
                    animate={{ rotate: [0, 10, -10, 0] }}
                    transition={{ duration: 2, repeat: Infinity, repeatDelay: 3 }}
                    className="w-10 h-10 rounded-xl bg-gradient-to-br from-amber-400 to-orange-500 flex items-center justify-center flex-shrink-0"
                >
                    {greeting.icon}
                </motion.div>

                {/* Text Content */}
                <div className="flex-1">
                    <motion.h2
                        className="text-lg font-semibold text-white"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        transition={{ delay: 0.2 }}
                    >
                        {greeting.text}
                    </motion.h2>
                    <motion.p
                        className="text-sm text-primary-300 mt-1"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1 }}
                        transition={{ delay: 0.3 }}
                    >
                        {activitySuggestion}
                    </motion.p>
                </div>
            </div>

            {/* Activity Badges */}
            <motion.div
                className="flex flex-wrap gap-2 mt-4"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.4 }}
            >
                {activities.map((activity, index) => (
                    <div
                        key={index}
                        className={`flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs ${activity.className}`}
                    >
                        <activity.icon className="w-3 h-3" />
                        <span>{activity.label}</span>
                    </div>
                ))}
            </motion.div>
        </motion.div>
    )
}

function getGreeting() {
    const hour = new Date().getHours()

    if (hour < 12) {
        return { text: 'Good morning!', icon: <Sun className="w-5 h-5 text-white" /> }
    } else if (hour < 17) {
        return { text: 'Good afternoon!', icon: <CloudSun className="w-5 h-5 text-white" /> }
    } else {
        return { text: 'Good evening!', icon: <Moon className="w-5 h-5 text-white" /> }
    }
}

function getActivitySuggestion(persona: string, aqi: number, aqiStatus: string) {
    const isGood = aqi <= 50 || aqiStatus === 'Good'
    const isModerate = (aqi > 50 && aqi <= 100) || aqiStatus === 'Moderate'

    if (isGood) {
        const suggestions: Record<string, string> = {
            'Athlete': 'Air quality is excellent for your outdoor training.',
            'Elderly': 'Perfect weather for a gentle walk outside.',
            'Children': 'Great day for outdoor play activities.',
            'Respiratory Condition': 'Conditions are favorable for light outdoor time.',
            'General Public': 'Air quality is excellent for outdoor activities.',
        }
        return suggestions[persona] || suggestions['General Public']
    } else if (isModerate) {
        const suggestions: Record<string, string> = {
            'Athlete': 'Consider reducing workout intensity outdoors.',
            'Elderly': 'Limit outdoor time to mornings or evenings.',
            'Children': 'Short outdoor play is okay, monitor for symptoms.',
            'Respiratory Condition': 'Use caution, carry medication when outside.',
            'General Public': 'Sensitive groups should limit outdoor exposure.',
        }
        return suggestions[persona] || suggestions['General Public']
    } else {
        const suggestions: Record<string, string> = {
            'Athlete': 'Move your workout indoors today.',
            'Elderly': 'Stay indoors and use air purification.',
            'Children': 'Keep children indoors today.',
            'Respiratory Condition': 'Avoid outdoor exposure, monitor symptoms.',
            'General Public': 'Reduce outdoor activities for everyone.',
        }
        return suggestions[persona] || suggestions['General Public']
    }
}

function getActivityBadges(aqi: number, persona: string) {
    const isGood = aqi <= 50
    const isModerate = aqi > 50 && aqi <= 100

    if (isGood) {
        return [
            { icon: Activity, label: 'Outdoor OK', className: 'bg-secondary-500/20 text-secondary-400' },
            { icon: Heart, label: 'Cardio OK', className: 'bg-rose-500/20 text-rose-400' },
        ]
    } else if (isModerate) {
        return [
            { icon: Shield, label: 'Use Caution', className: 'bg-amber-500/20 text-amber-400' },
            { icon: Activity, label: 'Light Activity', className: 'bg-secondary-500/20 text-secondary-400' },
        ]
    } else {
        return [
            { icon: AlertTriangle, label: 'Stay Alert', className: 'bg-red-500/20 text-red-400' },
            { icon: Home, label: 'Stay Indoors', className: 'bg-amber-500/20 text-amber-400' },
        ]
    }
}
