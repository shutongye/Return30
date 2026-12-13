-- PostgreSQL 16. All timestamps UTC. Only temporary objects are used.
SET TIME ZONE 'UTC';
CREATE TEMP TABLE people(pid text PRIMARY KEY, dob date NOT NULL, death timestamptz);
CREATE TEMP TABLE visits(eid text PRIMARY KEY, pid text REFERENCES people NOT NULL, kind text NOT NULL, a timestamptz NOT NULL, b timestamptz NOT NULL CHECK(b>=a));
CREATE TEMP TABLE dx(pid text REFERENCES people NOT NULL, code text NOT NULL, known timestamptz NOT NULL);
-- LOAD
CREATE INDEX ON visits(pid,kind,a);
CREATE INDEX ON dx(pid,known);
ANALYZE visits;
ANALYZE dx;
-- Running maximum handles nested stays. A continuous transfer is not a readmission.
CREATE TEMP TABLE spells AS
WITH ordered AS (
 SELECT *,max(b) OVER (PARTITION BY pid ORDER BY a,b,eid ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS prev_end
 FROM visits WHERE kind='IMP'
), marked AS (
 SELECT *,sum((prev_end IS NULL OR a>prev_end)::int) OVER (PARTITION BY pid ORDER BY a,b,eid) AS grp FROM ordered
)
SELECT pid,min(a) AS adm,max(b) AS dis FROM marked GROUP BY pid,grp;
CREATE UNIQUE INDEX ON spells(pid,adm);
ANALYZE spells;
-- Determine next stay BEFORE applying index eligibility. Examine every return for ED linkage.
CREATE TEMP TABLE cohort AS
WITH timeline AS (
 SELECT *,lead(adm) OVER(PARTITION BY pid ORDER BY adm) AS next_adm FROM spells
), eligible AS (
 SELECT *,extract(year FROM age(dis,dob))::int AS age_years
 FROM timeline JOIN people USING(pid)
 WHERE dis >= '2016-01-01' AND dis + interval '30 days' <= '2025-01-01'
 AND (death IS NULL OR death>dis+interval '30 days') AND adm>=dob+interval '18 years'
)
SELECT pid,dis,least(30.0,extract(epoch FROM next_adm-dis)/86400) AS days,age_years,round(extract(epoch FROM dis-adm)/86400,3) AS stay_days,
 (SELECT count(*) FROM spells s WHERE s.pid=i.pid AND s.adm>=i.adm-interval '365 days' AND s.adm<i.adm) AS prior_ip,
 (SELECT count(*) FROM visits v WHERE v.pid=i.pid AND kind='EMER' AND v.a>=i.adm-interval '365 days' AND v.a<i.adm) AS prior_ed,
 flags.*,
 coalesce(next_adm<=dis+interval '30 days',false)::int AS any30,
 EXISTS (SELECT FROM spells s JOIN visits v ON v.pid=s.pid AND v.kind='EMER'
 WHERE s.pid=i.pid AND s.adm>i.dis AND s.adm<=i.dis+interval '30 days'
 AND v.a>i.dis AND v.a BETWEEN s.adm-interval '24 hours' AND s.adm)::int AS ed30
FROM eligible i CROSS JOIN LATERAL (
 SELECT count(*) FILTER(WHERE code='59621000')>0 AS hypertension,
        count(*) FILTER(WHERE code='44054006')>0 AS diabetes,
        count(*) FILTER(WHERE code='88805009')>0 AS heart_failure
 FROM dx WHERE dx.pid=i.pid AND known<=i.dis
) flags ORDER BY pid,dis;
