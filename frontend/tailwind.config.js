/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        // Radiology-inspired dark palette.
        ink: {
          950: "#04080f",
          900: "#060d18",
          850: "#0a1424",
          800: "#0e1a2e",
          700: "#16263f",
          600: "#1f3350",
        },
        accent: {
          300: "#67e8f9",
          400: "#22d3ee",
          500: "#06b6d4",
          600: "#0891b2",
        },
        signal: {
          ok: "#34d399",
          warn: "#fbbf24",
          danger: "#f87171",
          info: "#a78bfa",
        },
      },
      fontFamily: {
        sans: [
          "Inter",
          "ui-sans-serif",
          "system-ui",
          "-apple-system",
          "Segoe UI",
          "sans-serif",
        ],
        mono: [
          "JetBrains Mono",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "monospace",
        ],
      },
      boxShadow: {
        panel: "0 1px 0 0 rgba(148, 163, 184, 0.06), 0 12px 32px -12px rgba(2, 8, 20, 0.9)",
        glow: "0 0 0 1px rgba(34, 211, 238, 0.25), 0 0 24px -6px rgba(34, 211, 238, 0.35)",
      },
      keyframes: {
        "fade-up": {
          "0%": { opacity: "0", transform: "translateY(6px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        "pulse-soft": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.45" },
        },
      },
      animation: {
        "fade-up": "fade-up 0.35s ease-out both",
        "pulse-soft": "pulse-soft 1.8s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
