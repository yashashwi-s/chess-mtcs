import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        board: {
          light: "#ebecd0",
          dark: "#739552",
          "light-hl": "#f5f682",
          "dark-hl": "#bbcc44",
          "light-sel": "#b9c5ff",
          "dark-sel": "#6b82c9",
        },
        surface: {
          primary: "#1a1a2e",
          secondary: "#16213e",
          card: "#1e2a47",
          "card-hover": "#253255",
        },
        accent: {
          DEFAULT: "#7c4dff",
          glow: "rgba(124, 77, 255, 0.25)",
          hover: "#9166ff",
        },
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "SF Mono", "monospace"],
      },
      animation: {
        pulse_dot: "pulse_dot 1.2s ease-in-out infinite",
      },
      keyframes: {
        pulse_dot: {
          "0%, 100%": { opacity: "0.3", transform: "scale(0.8)" },
          "50%": { opacity: "1", transform: "scale(1.2)" },
        },
      },
    },
  },
  plugins: [],
};

export default config;
