'use client'

import { motion } from 'framer-motion'
import { Zap, Flower2, Timer, Droplets, AlertTriangle, Shield, Heart, Wind } from 'lucide-react'

interface PersonaTipsProps {
    persona: string
    data: any
}

// Get tips based on persona AND current AQI level
function getTipsForPersona(persona: string, currentAQI: number, recommendations: any[]) {
    const isGood = currentAQI <= 50
    const isModerate = currentAQI > 50 && currentAQI <= 100
    const isUnhealthy = currentAQI > 100

    const tipsByPersona: Record<string, { title: string, tips: { icon: any, text: string }[] }> = {
        'Athlete': {
            title: 'Personalized Tips for Athlete Persona',
            tips: isGood ? [
                { icon: Zap, text: 'Perfect conditions for outdoor training.' },
                { icon: Flower2, text: 'Low pollen count.' },
                { icon: Timer, text: 'Ideal time for high-intensity intervals.' },
                { icon: Droplets, text: 'Stay hydrated.' },
            ] : isModerate ? [
                { icon: AlertTriangle, text: 'Reduce intensity of outdoor workouts.' },
                { icon: Timer, text: 'Best training time: early morning.' },
                { icon: Shield, text: 'Consider indoor alternatives.' },
                { icon: Droplets, text: 'Increase hydration breaks.' },
            ] : [
                { icon: AlertTriangle, text: 'Avoid outdoor training today.' },
                { icon: Shield, text: 'Move workouts indoors.' },
                { icon: Wind, text: 'Use air-purified gym if available.' },
                { icon: Heart, text: 'Monitor heart rate closely.' },
            ]
        },
        'Elderly': {
            title: 'Personalized Tips for Senior Health',
            tips: isGood ? [
                { icon: Timer, text: 'Best outdoor time: 9AM - 11AM' },
                { icon: Zap, text: 'Light walking recommended.' },
                { icon: Flower2, text: 'Allergen levels are low today.' },
                { icon: Heart, text: 'Good day for park visits.' },
            ] : isModerate ? [
                { icon: Timer, text: 'Limit outdoor time to 30 minutes.' },
                { icon: Shield, text: 'Stay near home when outside.' },
                { icon: Heart, text: 'Keep medications handy.' },
                { icon: Wind, text: 'Keep windows closed.' },
            ] : [
                { icon: AlertTriangle, text: 'Stay indoors today.' },
                { icon: Shield, text: 'Use air purifier if available.' },
                { icon: Heart, text: 'Monitor any respiratory symptoms.' },
                { icon: Droplets, text: 'Keep emergency contacts ready.' },
            ]
        },
        'Children': {
            title: 'Tips for Children\'s Health',
            tips: isGood ? [
                { icon: Zap, text: 'Great day for playground activities.' },
                { icon: Timer, text: 'Avoid peak sun hours (12-3PM).' },
                { icon: Droplets, text: 'Ensure regular hydration.' },
                { icon: Flower2, text: 'Low allergen exposure today.' },
            ] : isModerate ? [
                { icon: Timer, text: 'Limit outdoor play to 1 hour.' },
                { icon: Shield, text: 'Prefer shaded play areas.' },
                { icon: AlertTriangle, text: 'Watch for coughing or discomfort.' },
                { icon: Droplets, text: 'Increase water intake.' },
            ] : [
                { icon: AlertTriangle, text: 'Keep children indoors today.' },
                { icon: Shield, text: 'Indoor activities recommended.' },
                { icon: Heart, text: 'Monitor for breathing difficulties.' },
                { icon: Wind, text: 'Use air purification indoors.' },
            ]
        },
        'Respiratory Condition': {
            title: 'Respiratory Health Advisory',
            tips: isGood ? [
                { icon: Zap, text: 'Current conditions are favorable.' },
                { icon: Timer, text: 'Carry inhaler as precaution.' },
                { icon: Flower2, text: 'Pollen levels are manageable.' },
                { icon: Heart, text: 'Safe for light outdoor activity.' },
            ] : isModerate ? [
                { icon: AlertTriangle, text: 'Limit outdoor exposure.' },
                { icon: Shield, text: 'Keep rescue inhaler nearby.' },
                { icon: Timer, text: 'Avoid outdoor time during rush hours.' },
                { icon: Wind, text: 'Use N95 mask if going outside.' },
            ] : [
                { icon: AlertTriangle, text: 'High risk - stay indoors.' },
                { icon: Shield, text: 'Use air purifier on high.' },
                { icon: Heart, text: 'Monitor peak flow readings.' },
                { icon: Droplets, text: 'Contact doctor if symptoms worsen.' },
            ]
        },
        'General Public': {
            title: 'General Health Tips',
            tips: isGood ? [
                { icon: Zap, text: 'Good conditions for outdoor activities.' },
                { icon: Flower2, text: 'Air quality is satisfactory.' },
                { icon: Timer, text: 'Best time for outdoor exercise.' },
                { icon: Droplets, text: 'Stay hydrated throughout the day.' },
            ] : isModerate ? [
                { icon: AlertTriangle, text: 'Sensitive groups should be cautious.' },
                { icon: Timer, text: 'Limit prolonged outdoor exertion.' },
                { icon: Shield, text: 'Consider wearing a mask outdoors.' },
                { icon: Wind, text: 'Keep indoor air clean.' },
            ] : [
                { icon: AlertTriangle, text: 'Everyone may experience effects.' },
                { icon: Shield, text: 'Reduce outdoor activities.' },
                { icon: Wind, text: 'Use N95 masks when outside.' },
                { icon: Heart, text: 'Monitor health symptoms.' },
            ]
        },
    }

    return tipsByPersona[persona] || tipsByPersona['General Public']
}

export default function PersonaTips({ persona, data }: PersonaTipsProps) {
    const currentAQI = data?.current || 50
    const recommendations = data?.recommendations || []
    const personaData = getTipsForPersona(persona, currentAQI, recommendations)

    // Get persona icon
    const personaIcons: Record<string, string> = {
        'Athlete': '🏃',
        'Elderly': '👴',
        'Children': '👶',
        'Respiratory Condition': '🫁',
        'General Public': '👤',
    }

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.2 }}
            className="glass-card p-5 h-full"
        >
            {/* Header with icon */}
            <div className="flex items-center gap-2 mb-4">
                <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-primary-400 to-secondary-500 flex items-center justify-center">
                    <span className="text-sm">{personaIcons[persona] || '👤'}</span>
                </div>
                <h3 className="text-sm font-semibold text-white/90">{personaData.title}</h3>
            </div>

            {/* Tips List */}
            <div className="space-y-3">
                {personaData.tips.map((tip, index) => (
                    <motion.div
                        key={index}
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: 0.3 + index * 0.1 }}
                        className="flex items-start gap-3"
                    >
                        <div className="w-6 h-6 rounded-md bg-white/10 flex items-center justify-center flex-shrink-0 mt-0.5">
                            <tip.icon className="w-3.5 h-3.5 text-primary-300" />
                        </div>
                        <p className="text-sm text-white/70 leading-relaxed">{tip.text}</p>
                    </motion.div>
                ))}
            </div>
        </motion.div>
    )
}
