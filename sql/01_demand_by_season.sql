-- Average demand by season and year
SELECT
    season,
    yr,
    COUNT(*) AS days,
    ROUND(AVG(demand), 1) AS avg_demand,
    ROUND(MAX(demand), 0) AS peak_demand
FROM daily_demand
GROUP BY season, yr
ORDER BY yr, season;
