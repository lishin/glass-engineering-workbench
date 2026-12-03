use glass_engineering_workbench::db::DatabaseService;

#[test]
fn curated_patent_examples_import_with_basis_and_provenance() {
    let dir = tempfile::tempdir().unwrap();
    let db = DatabaseService::new(dir.path().join("fixture.duckdb")).unwrap();
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data/public_patent_glass_examples.csv");
    let dataset = db.import_file(&fixture, "patent examples").unwrap();
    assert_eq!(dataset.rows, 60);
    let query = format!(
        "SELECT basis,COUNT(*) AS n FROM \"{}\" WHERE provenance='patent_disclosure' GROUP BY basis ORDER BY basis",
        dataset.table_name
    );
    let result = db.query(&query, 10).unwrap();
    assert_eq!(result.rows.len(), 2);
    let total: usize = result
        .rows
        .iter()
        .map(|r| r[1].parse::<usize>().unwrap())
        .sum();
    assert_eq!(total, 60);
    let page = db.preview(&dataset.table_name, 0, 40, None, None).unwrap();
    assert_eq!(page.rows.len(), 40);
    assert!(page.columns.contains(&"source_record_id".to_string()));
}
