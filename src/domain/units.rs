pub fn celsius_to_kelvin(value: f64) -> f64 {
    value + 273.15
}
pub fn kelvin_to_celsius(value: f64) -> f64 {
    value - 273.15
}
pub fn gcm3_to_kgm3(value: f64) -> f64 {
    value * 1000.0
}
pub fn gpa_to_mpa(value: f64) -> f64 {
    value * 1000.0
}
pub fn cte_1e7_to_1e6(value: f64) -> f64 {
    value / 10.0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    Celsius,
    Kelvin,
    Pascal,
    Megapascal,
    Gigapascal,
    GramPerCm3,
    KgPerM3,
    Ppm,
    WtPercent,
    Micrometer,
    Millimeter,
    Meter,
    Cte1e7,
    Cte1e6,
}

pub fn convert_unit(value: f64, from: Unit, to: Unit) -> anyhow::Result<f64> {
    anyhow::ensure!(value.is_finite(), "value must be finite");
    let dimension = |u: Unit| match u {
        Unit::Celsius | Unit::Kelvin => 0,
        Unit::Pascal | Unit::Megapascal | Unit::Gigapascal => 1,
        Unit::GramPerCm3 | Unit::KgPerM3 => 2,
        Unit::Ppm | Unit::WtPercent => 3,
        Unit::Micrometer | Unit::Millimeter | Unit::Meter => 4,
        Unit::Cte1e7 | Unit::Cte1e6 => 5,
    };
    anyhow::ensure!(dimension(from) == dimension(to), "incompatible units");
    let canonical = match from {
        Unit::Celsius => value + 273.15,
        Unit::Kelvin => value,
        Unit::Pascal => value,
        Unit::Megapascal => value * 1e6,
        Unit::Gigapascal => value * 1e9,
        Unit::GramPerCm3 => value * 1000.0,
        Unit::KgPerM3 => value,
        Unit::Ppm => value,
        Unit::WtPercent => value * 10000.0,
        Unit::Micrometer => value * 1e-6,
        Unit::Millimeter => value * 1e-3,
        Unit::Meter => value,
        Unit::Cte1e7 => value * 1e-7,
        Unit::Cte1e6 => value * 1e-6,
    };
    Ok(match to {
        Unit::Celsius => canonical - 273.15,
        Unit::Kelvin => canonical,
        Unit::Pascal => canonical,
        Unit::Megapascal => canonical / 1e6,
        Unit::Gigapascal => canonical / 1e9,
        Unit::GramPerCm3 => canonical / 1000.0,
        Unit::KgPerM3 => canonical,
        Unit::Ppm => canonical,
        Unit::WtPercent => canonical / 10000.0,
        Unit::Micrometer => canonical / 1e-6,
        Unit::Millimeter => canonical / 1e-3,
        Unit::Meter => canonical,
        Unit::Cte1e7 => canonical / 1e-7,
        Unit::Cte1e6 => canonical / 1e-6,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversions() {
        assert!((kelvin_to_celsius(celsius_to_kelvin(700.0)) - 700.0).abs() < 1e-9);
        assert_eq!(gcm3_to_kgm3(2.4), 2400.0);
        assert_eq!(gpa_to_mpa(75.0), 75000.0);
        assert_eq!(cte_1e7_to_1e6(38.0), 3.8);
        assert_eq!(
            convert_unit(75.0, Unit::Gigapascal, Unit::Megapascal).unwrap(),
            75000.0
        );
        assert_eq!(
            convert_unit(1.0, Unit::WtPercent, Unit::Ppm).unwrap(),
            10000.0
        );
        assert!(convert_unit(1.0, Unit::Kelvin, Unit::Meter).is_err());
    }
}
