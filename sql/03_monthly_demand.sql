-- Monthly demand trend
SELECT
    mnth,
    ROUND(AVG(demand), 1) AS avg_demand,
    ROUND(STDDEV(demand), 1) AS std_demand,
    COUNT(*) AS days
FROM daily_demand
GROUP BY mnth
ORDER BY mnth;
