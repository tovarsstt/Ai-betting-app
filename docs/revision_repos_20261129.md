# Revisión de 8 repos, 2026-11-29

Clonados superficialmente en una carpeta aislada y **solo leídos**: no se instaló ni ejecutó nada. Revisé README, archivos de hooks/instalación y, donde importaba, la documentación de privacidad. No es una auditoría de todo el código.

| Repo | Qué hace | Decisión |
|---|---|---|
| elementalsouls/Claude-BugHunter | 85 skills de caza de bugs y red team para Claude Code | No instalado (se activan solos y es herramienta ofensiva). Idea usada: revisar **solo nuestra app**; salió `math_engine.py` abierto a la red. No usar contra Stake ni terceros sin autorización. |
| google-labs-code/stitch-skills | skills de diseño para Google Stitch | Descartado: necesita el MCP y cuenta de Stitch; ya hay skill de diseño. |
| XiaoYouChR/Ghost-Downloader-3 | gestor de descargas de escritorio (GPL-3), patrocinado por proxies residenciales | Descartado: sin uso para el motor; las descargas se hacen con curl. |
| backnotprop/plannotator | revisar y anotar en el navegador planes y diffs del agente, con hooks | Útil como opción. No instalado: añade hooks a Claude Code y esa configuración la decide el usuario. Si se instala: `--minimal` y `PLANNOTATOR_SHARE=disabled`. |
| n8n-io/nod | agente con navegador propio que hace trámites en sitios | Descartado: actúa en sitios con tus sesiones; no aporta al motor y no debe tocar cuentas de apuestas. |
| ag-ui-protocol/ag-ui | protocolo de eventos entre agentes y pantallas | Descartado por ahora: la app no tiene un agente que transmita en vivo. |
| thedotmack/claude-mem | memoria automática con hooks que captura la actividad de herramientas | No instalado: analítica anónima activada por defecto, flujo de inicio de sesión y nube de pago opcional, guarda capturas. Ya hay memoria en archivos. |
| Ebony-Vinyl/dsh-our-free-model | plugin de DeepSeek Harness con modelos "gratis sin cuenta" | **No instalar.** Con un botón importa credenciales de Claude Code, Codex y Gemini y las usa para peticiones; la vía gratis usa pasarelas de terceros que pueden registrar los prompts; incluye binarios y un instalador de Windows y un build de Mac sin firmar. Usar tokens de suscripción fuera de la app oficial puede violar sus términos y costar la cuenta. |

## Cambio aplicado
`scripts/math_engine.py` escuchaba en toda la red sin llave y su `/evolve` cambia el cálculo. Ahora solo en 127.0.0.1 (el servidor ya lo llamaba así).

## Acceso desde el Wi-Fi (corregido)
Sin `APP_TOKEN` la API (3001) y la app (5173) solo responden en esta Mac, y otra página web no puede llamar a la API.
Para usarla en el teléfono: poner `APP_TOKEN=<clave larga elegida por ti>` en `.env`, reiniciar, y visitar `/unlock?token=...` una vez en cada dispositivo.
