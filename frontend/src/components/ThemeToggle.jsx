import { Moon, Sun } from "lucide-react";
import IconButton from "./IconButton";
import { useTheme } from "../lib/theme";

export default function ThemeToggle() {
  const { theme, toggle } = useTheme();
  return (
    <IconButton label={theme === "dark" ? "Use light mode" : "Use dark mode"} onClick={toggle}>
      {theme === "dark" ? <Sun size={19} /> : <Moon size={19} />}
    </IconButton>
  );
}
