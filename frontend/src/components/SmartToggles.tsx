'use client'

import { useState } from 'react'
import { motion } from 'framer-motion'
import { Sparkles, Brain, Moon } from 'lucide-react'

interface SmartTogglesProps {
    data: any
}

interface Toggle {
    id: string
    label: string
    icon: any
    defaultActive: boolean
}

export default function SmartToggles({ data }: SmartTogglesProps) {
    const [toggles, setToggles] = useState<Record<string, boolean>>({
        autoPurify: true,
        smartMode: false,
        nightMode: false,
    })

    const toggleItems: Toggle[] = [
        { id: 'autoPurify', label: 'Auto-Purify', icon: Sparkles, defaultActive: true },
        { id: 'smartMode', label: 'Smart Mode', icon: Brain, defaultActive: false },
        { id: 'nightMode', label: 'Night Mode', icon: Moon, defaultActive: false },
    ]

    const handleToggle = (id: string) => {
        setToggles(prev => ({ ...prev, [id]: !prev[id] }))
    }

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.4 }}
            className="glass-card p-5 h-full"
        >
            <div className="space-y-4">
                {toggleItems.map((item, index) => (
                    <motion.div
                        key={item.id}
                        initial={{ opacity: 0, x: -10 }}
                        animate={{ opacity: 1, x: 0 }}
                        transition={{ delay: 0.5 + index * 0.1 }}
                        className="flex items-center justify-between"
                    >
                        <div className="flex items-center gap-3">
                            <item.icon className="w-4 h-4 text-white/50" />
                            <span className="text-sm text-white/80">{item.label}</span>
                        </div>

                        {/* Toggle Switch */}
                        <motion.button
                            onClick={() => handleToggle(item.id)}
                            className={`relative w-12 h-6 rounded-full transition-all duration-300 ${toggles[item.id]
                                    ? 'bg-gradient-to-r from-secondary-500 to-primary-500'
                                    : 'bg-white/10'
                                }`}
                            whileTap={{ scale: 0.95 }}
                        >
                            <motion.div
                                className="absolute top-1 left-1 w-4 h-4 bg-white rounded-full shadow-md"
                                animate={{ x: toggles[item.id] ? 24 : 0 }}
                                transition={{ type: "spring", stiffness: 500, damping: 30 }}
                            />
                        </motion.button>
                    </motion.div>
                ))}
            </div>
        </motion.div>
    )
}
