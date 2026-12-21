# Idiolect promo film

Remotion project for the 55s motion-graphics film embedded at the end of `site/index.html`.

```bash
npm i
npm run studio   # preview & tweak
npm run render   # → out/idiolect-promo.mp4, then copy to site/assets/promo/
```

UI is redrawn from the real app (`Sources/IdiolectApp/UI/HUD/FloatingHUDPanel.swift`, `Theme/IdiolectTheme.swift`)
with demo data; the pronunciation map follows `site/index.html` `#vec-studio`.
