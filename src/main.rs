mod ui;

use anyhow::Result;
use glass_engineering_workbench::{
    db::DatabaseService,
    services::{
        ai_bridge::{DEFAULT_AI_PORT, try_handle_cli_args, write_agent_config_files},
        cli::default_engine_config,
        engine::Engine,
        server::{start_server, stop_publishing},
    },
};
use gpui_kit::component::{
    Root,
    theme::{Theme, ThemeMode},
};
use gpui_kit::*;
use std::{path::PathBuf, sync::Arc};
use ui::Workbench;

fn main() -> Result<()> {
    let path = std::env::var_os("GLASS_WORKBENCH_DB")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let base = std::env::var_os("LOCALAPPDATA")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            base.join("GlassEngineeringWorkbench")
                .join("workbench.duckdb")
        });
    let db = DatabaseService::new(path)?;

    if try_handle_cli_args(&db)? {
        return Ok(());
    }

    let _ = write_agent_config_files();

    let engine = Engine::new(db.clone(), default_engine_config(&db.path));
    if let Err(e) = start_server(Arc::clone(&engine), DEFAULT_AI_PORT, "gui") {
        eprintln!("AI bridge unavailable: {e:#}");
    }

    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        tracing_subscriber::EnvFilter::new("off,glass_engineering_workbench=info")
    });
    tracing_subscriber::fmt().with_env_filter(env_filter).init();

    gpui_kit::application().run(move |cx| {
        gpui_kit::init(cx);
        Theme::change(ThemeMode::Light, None, cx);
        let bounds = Bounds::centered(None, size(px(1440.), px(900.)), cx);
        let engine_for_win = Arc::clone(&engine);
        if let Err(err) = cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                focus: true,
                show: true,
                ..Default::default()
            },
            |window, cx| {
                let engine_for_close = Arc::clone(&engine_for_win);
                window.on_window_should_close(cx, move |_window, _cx| {
                    stop_publishing(&engine_for_close);
                    std::process::exit(0);
                });
                let view = cx.new(|cx| Workbench::new(window, cx, db, engine_for_win));
                view.update(cx, |state, cx| {
                    state.bootstrap(cx);
                    state.start_engine_listener(cx);
                });
                cx.new(|cx| Root::new(view, window, cx))
            },
        ) {
            eprintln!("Failed to open Glass Engineering Workbench window: {err:?}");
        }
    });
    Ok(())
}
