import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "YashChessNet — Play Against Your Engine",
  description: "Play chess against a custom neural network engine with real-time evaluation and Stockfish comparison.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="bg-surface-primary text-gray-200 font-sans antialiased">
        {children}
      </body>
    </html>
  );
}
