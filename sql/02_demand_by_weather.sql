-- Weather impact on daily rentals
SELECT
    weathersit,
    COUNT(*) AS days,
    ROUND(AVG(demand), 1) AS avg_demand,
    ROUND(AVG(temp), 3) AS avg_temp,
    ROUND(AVG(hum), 3) AS avg_humidity
FROM daily_demand
GROUP BY weathersit
ORDER BY weathersit;
