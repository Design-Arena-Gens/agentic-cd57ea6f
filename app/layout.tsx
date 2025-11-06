import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Video Insight Agent",
  description: "Extract slide snapshots and transcripts from videos to generate documentation."
};

export default function RootLayout({
  children
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
