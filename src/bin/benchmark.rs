use anyhow::Result;
use glass_engineering_workbench::db::DatabaseService;
use std::{fs, path::PathBuf, time::Instant};

fn main() -> Result<()> {
    let rows: usize = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "100000".into())
        .parse()?;
    if rows == 0 || rows > 1_000_000 {
        anyhow::bail!("rows must be 1..=1000000");
    }
    let base = PathBuf::from("target/benchmark");
    fs::create_dir_all(&base)?;
    let csv_path = base.join(format!("synthetic_{rows}.csv"));
    let db_path = base.join(format!("synthetic_{rows}.duckdb"));
    if db_path.exists() {
        anyhow::bail!("benchmark DB already exists: {}", db_path.display());
    }
    let build = Instant::now();
    let mut writer = csv::Writer::from_path(&csv_path)?;
    writer.write_record([
        "id",
        "SiO2",
        "Al2O3",
        "B2O3",
        "density",
        "young_modulus",
        "tg",
        "cte",
        "provenance",
    ])?;
    for i in 0..rows {
        writer.write_record([
            i.to_string(),
            format!("{:.2}", 55.0 + (i % 160) as f64 / 10.0),
            format!("{:.2}", 10.0 + (i % 150) as f64 / 10.0),
            format!("{:.2}", (i % 100) as f64 / 10.0),
            format!("{:.3}", 2.3 + (i % 55) as f64 / 1000.0),
            format!("{:.2}", 68.0 + (i % 130) as f64 / 10.0),
            format!("{}", 650 + i % 110),
            format!("{:.2}", 32.0 + (i % 100) as f64 / 10.0),
            "synthetic".into(),
        ])?;
    }
    writer.flush()?;
    let generated_ms = build.elapsed().as_secs_f64() * 1000.0;
    let db = DatabaseService::new(db_path)?;
    let started = Instant::now();
    let dataset = db.import_file(&csv_path, "benchmark")?;
    let import_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    let result = db.query(
        &format!(
            "SELECT COUNT(*), AVG(young_modulus) FROM \"{}\" WHERE Al2O3 > 15",
            dataset.table_name
        ),
        10,
    )?;
    let query_ms = started.elapsed().as_secs_f64() * 1000.0;
    let started = Instant::now();
    let page = db.preview(&dataset.table_name, 0, 40, None, None)?;
    let first_page_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "rows={rows} generated_ms={generated_ms:.1} import_ms={import_ms:.1} query_ms={query_ms:.1} first_page_ms={first_page_ms:.1} page_rows={} aggregate={:?}",
        page.rows.len(),
        result.rows
    );
    Ok(())
}
