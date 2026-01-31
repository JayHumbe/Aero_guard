# AeroGuard Frontend

Modern, minimalist, and animated frontend for AeroGuard air quality forecasting system.

## Tech Stack

- **Next.js 14** - React framework with App Router
- **TypeScript** - Type safety
- **Tailwind CSS** - Utility-first styling
- **Framer Motion** - Smooth animations
- **Recharts** - Beautiful charts
- **Lucide React** - Modern icons

## Features

✨ **Glassmorphism UI** - Modern glass effect design
🎨 **Smooth Animations** - Framer Motion powered transitions
📊 **Interactive Charts** - Real-time forecast visualization
🗺️ **Pollution Heatmap** - Visual sensor network display
📱 **Fully Responsive** - Mobile-first design
⚡ **Fast Performance** - Optimized with Next.js 14

## Setup

1. Install dependencies:
```bash
npm install
```

2. Run development server:
```bash
npm run dev
```

3. Open [http://localhost:3000](http://localhost:3000)

## Build for Production

```bash
npm run build
npm start
```

## Connect to Backend

Edit `src/lib/api.ts` to connect to your Python backend:

```typescript
export async function fetchAirQualityData(city: string) {
  const response = await fetch(`http://localhost:8000/api/forecast?city=${city}`)
  return response.json()
}
```

## Project Structure

```
src/
├── app/
│   ├── layout.tsx       # Root layout
│   ├── page.tsx         # Home page
│   └── globals.css      # Global styles
├── components/
│   ├── Header.tsx       # App header
│   ├── MetricsGrid.tsx  # Metrics cards
│   ├── ForecastChart.tsx # Forecast chart
│   ├── PollutionMap.tsx  # Heatmap
│   └── Recommendations.tsx # Health tips
└── lib/
    └── api.ts           # API functions
```

## Customization

### Colors
Edit `tailwind.config.js` to change theme colors:
```js
colors: {
  primary: '#0ea5e9',
  secondary: '#06b6d4',
  accent: '#10b981',
}
```

### Animations
Modify animation durations in components using Framer Motion props.

## License

MIT
