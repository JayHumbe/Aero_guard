'use client'

import { motion, useMotionValue, useSpring, useTransform } from 'framer-motion'
import { useEffect, useState } from 'react'

export default function AnimatedBackground() {
    const [mounted, setMounted] = useState(false)
    const [dimensions, setDimensions] = useState({ width: 1000, height: 1000 })

    // Mouse interaction
    const mouseX = useMotionValue(0)
    const mouseY = useMotionValue(0)
    const springConfig = { damping: 20, stiffness: 100 }
    const x = useSpring(mouseX, springConfig)
    const y = useSpring(mouseY, springConfig)

    useEffect(() => {
        setMounted(true)
        setDimensions({
            width: window.innerWidth,
            height: window.innerHeight
        })

        const handleMove = (e: MouseEvent) => {
            mouseX.set(e.clientX)
            mouseY.set(e.clientY)
        }

        const handleResize = () => {
            setDimensions({
                width: window.innerWidth,
                height: window.innerHeight
            })
        }

        window.addEventListener('mousemove', handleMove)
        window.addEventListener('resize', handleResize)

        return () => {
            window.removeEventListener('mousemove', handleMove)
            window.removeEventListener('resize', handleResize)
        }
    }, [mouseX, mouseY])

    // Always call hooks at the top level
    // Transform values for parallax layers
    const moveX1 = useTransform(x, [0, dimensions.width], [20, -20])
    const moveY1 = useTransform(y, [0, dimensions.height], [20, -20])

    const moveX2 = useTransform(x, [0, dimensions.width], [-30, 30])
    const moveY2 = useTransform(y, [0, dimensions.height], [-30, 30])

    const moveX3 = useTransform(x, [0, dimensions.width], [40, -40])
    const moveY3 = useTransform(y, [0, dimensions.height], [40, -40])

    // Now we can return null safely if not mounted (though often better to just render empty div)
    if (!mounted) return <div className="fixed inset-0 bg-slate-950 -z-10" />

    return (
        <div className="fixed inset-0 overflow-hidden bg-slate-950 -z-10">
            {/* 1. Deep Space Base Gradient */}
            <div className="absolute inset-0 bg-gradient-to-br from-slate-950 via-slate-900 to-indigo-950 opacity-90" />

            {/* 2. Interactive Mesh Gradient Blobs */}
            <motion.div
                style={{ x: moveX1, y: moveY1 }}
                className="absolute top-0 right-0 w-[800px] h-[800px] bg-purple-600/20 rounded-full blur-[120px] mix-blend-screen"
                animate={{
                    scale: [1, 1.2, 1],
                    opacity: [0.3, 0.5, 0.3],
                    rotate: [0, 90, 0]
                }}
                transition={{ duration: 20, repeat: Infinity, ease: "easeInOut" }}
            />

            <motion.div
                style={{ x: moveX2, y: moveY2 }}
                className="absolute bottom-0 left-0 w-[600px] h-[600px] bg-cyan-500/20 rounded-full blur-[100px] mix-blend-screen"
                animate={{
                    scale: [1, 1.3, 1],
                    opacity: [0.2, 0.4, 0.2],
                    rotate: [0, -60, 0]
                }}
                transition={{ duration: 15, repeat: Infinity, ease: "easeInOut", delay: 1 }}
            />

            <motion.div
                style={{ x: moveX3, y: moveY3 }}
                className="absolute bottom-1/4 right-1/4 w-[500px] h-[500px] bg-indigo-500/20 rounded-full blur-[110px] mix-blend-screen"
                animate={{
                    scale: [1, 1.1, 1],
                    x: [0, 50, 0],
                    y: [0, -30, 0]
                }}
                transition={{ duration: 18, repeat: Infinity, ease: "easeInOut", delay: 2 }}
            />

            {/* 3. Dynamic "Wind" Particles */}
            <div className="absolute inset-0 perspective-[1000px]">
                {Array.from({ length: 40 }).map((_, i) => (
                    <Particle key={i} index={i} />
                ))}
            </div>

            {/* 4. Perspective Grid Floor */}
            <div
                className="absolute bottom-[-100px] left-[-50%] right-[-50%] h-[500px] opacity-20 pointer-events-none"
                style={{
                    background: 'linear-gradient(transparent 0%, rgba(34, 211, 238, 0.1) 1px, transparent 1px), linear-gradient(90deg, transparent 0%, rgba(34, 211, 238, 0.1) 1px, transparent 1px)',
                    backgroundSize: '80px 80px',
                    transform: 'perspective(1000px) rotateX(60deg)',
                    maskImage: 'linear-gradient(to bottom, transparent, black)'
                }}
            />

            {/* 5. Shooting Star Overlay */}
            <ShootingStars />

            {/* 6. Scanline Overlay (Retro/Tech feel) */}
            <div className="absolute inset-0 bg-[url('/scanlines.png')] opacity-[0.02] mix-blend-overlay pointer-events-none" />
        </div>
    )
}

function Particle({ index }: { index: number }) {
    const randomDelay = Math.random() * 5
    const randomDuration = 10 + Math.random() * 10
    const randomSize = 2 + Math.random() * 3

    return (
        <motion.div
            className="absolute rounded-full bg-white"
            style={{
                left: `${Math.random() * 100}%`,
                top: `${Math.random() * 100}%`,
                width: randomSize,
                height: randomSize,
                boxShadow: `0 0 ${randomSize * 2}px rgba(255, 255, 255, 0.5)`
            }}
            animate={{
                y: [0, -500],
                x: [0, Math.random() < 0.5 ? 50 : -50],
                opacity: [0, 0.6, 0],
                scale: [0, 1, 0]
            }}
            transition={{
                duration: randomDuration,
                delay: randomDelay,
                repeat: Infinity,
                ease: "linear"
            }}
        />
    )
}

function ShootingStars() {
    return (
        <>
            {Array.from({ length: 3 }).map((_, i) => (
                <motion.div
                    key={`star-${i}`}
                    className="absolute h-[1px] bg-gradient-to-r from-transparent via-cyan-200 to-transparent w-[150px] rotate-[135deg]"
                    style={{
                        top: `${Math.random() * 50}%`,
                        left: `${Math.random() * 20 + 80}%`,
                    }}
                    animate={{
                        x: ['-200%', '-500%'],
                        y: ['200%', '500%'],
                        opacity: [0, 1, 0]
                    }}
                    transition={{
                        duration: 2,
                        repeat: Infinity,
                        delay: i * 8 + Math.random() * 5,
                        repeatDelay: 10 + Math.random() * 10,
                        ease: "easeOut"
                    }}
                />
            ))}
        </>
    )
}
