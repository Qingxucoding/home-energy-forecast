"""Acquire official UCI235 originals without modification; no model training."""
import os,sys,json,time,hashlib,urllib.request,zipfile,shutil,datetime,traceback,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if os.name!="posix":
    raise RuntimeError("Run only in the verified cloud workspace")
C=json.loads((ROOT/"configs/action3_data_source.json").read_text())
RAW=ROOT/"data/raw"/C["intake_id"];MAN=ROOT/"data/manifests"/C["intake_id"];REPORT=ROOT/"reports/action3_data_acceptance_20261114"
if any(p.exists() for p in [RAW,MAN,REPORT]):raise RuntimeError("Intake path exists; inspect artifacts before retrying")
if shutil.disk_usage(ROOT).free<1024**3:raise RuntimeError("Less than 1GiB free for intake")
for p in [RAW,MAN,REPORT]:p.mkdir()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()
def emit(event,**kw):print(json.dumps({"event":event,**kw},ensure_ascii=True),flush=True)
def request(url):
    return urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"home-energy-data-acceptance/0.1","Accept-Encoding":"identity"}),timeout=45)
def receipt(r,body):
    return {"requested_at_utc":now(),"final_url":r.url,"http_status":r.status,"content_type":r.headers.get("Content-Type"),"content_length_header":r.headers.get("Content-Length"),"etag":r.headers.get("ETag"),"last_modified":r.headers.get("Last-Modified"),"response_bytes":len(body),"response_sha256":hashlib.sha256(body).hexdigest()}
summary={"status":"running","intake_id":C["intake_id"],"started_at_utc":now(),"raw_dir":str(RAW.relative_to(ROOT)),"manifest_dir":str(MAN.relative_to(ROOT)),"scope":C["scope"],"raw_intake_accepted":False,"real_data_training_or_evaluation_started":False,"protocol_frozen":False}
write_json(REPORT/"acquisition_result.json",summary);start=time.perf_counter()
try:
    emit("official_metadata_started")
    with request(C["metadata_api"]) as r:
        body=r.read();meta_receipt=receipt(r,body)
    metadata=json.loads(body)
    if metadata.get("data",{}).get("uci_id")!=235:raise RuntimeError("Wrong official metadata")
    (MAN/"official_metadata.json").write_bytes(body)
    write_json(MAN/"official_metadata_receipt.json",meta_receipt)
    with request(C["publisher_page"]) as r:
        body=r.read();page_receipt=receipt(r,body)
    page=html.unescape(body.decode("utf-8",errors="strict").replace("\\/","/"))
    license_link_seen="creativecommons.org/licenses/by/4.0" in page
    if not license_link_seen:raise RuntimeError("Official page license evidence not detected; inspect source")
    write_json(MAN/"official_page_evidence.json",{"publisher_page":C["publisher_page"],"receipt":page_receipt,"license_id":C["license_id"],"license_url":C["license_url"],"license_link_seen":True,"evidence_text":"CC BY 4.0","dataset_doi":C["doi"],"full_html_saved":False})
    emit("official_license_verified",license_id=C["license_id"])
    target=RAW/"source.zip";attempts=[];downloaded=False
    for attempt in range(1,4):
        partial=RAW/("download_attempt_"+str(attempt)+".part")
        t=time.perf_counter();record={"attempt":attempt,"started_at_utc":now(),"url":C["archive_url"]}
        try:
            with request(C["archive_url"]) as r,partial.open("xb") as f:
                length=0
                for chunk in iter(lambda:r.read(1048576),b""):
                    length+=len(chunk)
                    if length>C["archive_size_limit_bytes"]:raise RuntimeError("Archive exceeds configured byte limit")
                    f.write(chunk)
                record.update({"final_url":r.url,"http_status":r.status,"content_length_header":r.headers.get("Content-Length"),"etag":r.headers.get("ETag"),"last_modified":r.headers.get("Last-Modified")})
            if record["content_length_header"] and int(record["content_length_header"])!=partial.stat().st_size:raise RuntimeError("Download length mismatch")
            if not zipfile.is_zipfile(partial):raise RuntimeError("Downloaded response is not ZIP")
            if target.exists():raise RuntimeError("Canonical archive unexpectedly exists")
            partial.rename(target);record.update({"status":"completed","bytes":target.stat().st_size,"sha256":sha(target),"wall_seconds":time.perf_counter()-t});attempts.append(record);downloaded=True
            write_json(MAN/"download_attempts.json",attempts);break
        except Exception as e:
            record.update({"status":"failed","error":type(e).__name__+": "+str(e),"partial_bytes":partial.stat().st_size if partial.exists() else None,"wall_seconds":time.perf_counter()-t});attempts.append(record);write_json(MAN/"download_attempts.json",attempts)
            if attempt==3:raise
    if not downloaded:raise RuntimeError("No completed archive")
    emit("archive_downloaded",bytes=target.stat().st_size)
    with zipfile.ZipFile(target) as z:
        members=z.infolist()
        if sum(x.file_size for x in members)>C["uncompressed_size_limit_bytes"]:raise RuntimeError("Uncompressed size exceeds configured limit")
        for m in members:
            p=Path(m.filename)
            if p.is_absolute() or ".." in p.parts or ((m.external_attr>>16)&0o170000)==0o120000:raise RuntimeError("Unsafe ZIP member")
        if C["expected_member"] not in z.namelist():raise RuntimeError("Expected original text member absent")
        bad=z.testzip()
        if bad is not None:raise RuntimeError("ZIP CRC failure: "+bad)
        out=RAW/C["expected_member"]
        with z.open(C["expected_member"]) as src,out.open("xb") as dst:shutil.copyfileobj(src,dst,1048576)
        member=z.getinfo(C["expected_member"])
        if out.stat().st_size!=member.file_size:raise RuntimeError("Extracted byte count mismatch")
        zip_members=[{"name":m.filename,"uncompressed_bytes":m.file_size,"compressed_bytes":m.compress_size,"crc32":format(m.CRC,"08x")} for m in members]
    files=[{"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":sha(p),"role":role} for p,role in [(target,"official_original_archive"),(out,"exact_unmodified_original_member")]]
    attribution="# Dataset attribution\n\nGeorges Hebrail and Alice Berard (2006). Individual Household Electric Power Consumption. UCI Machine Learning Repository. DOI: "+C["doi"]+".\n\nPublisher: "+C["publisher_page"]+"\nLicense: CC BY 4.0 ("+C["license_url"]+") as observed on the official publisher page.\nRetrieved: "+now()+"\n\nOriginal archive/member bytes are retained without modification. Project quality diagnostics are derived outputs. This record does not establish timestamps as UTC or guarantee applicability beyond this single household.\n"
    (MAN/"ATTRIBUTION.md").write_text(attribution,encoding="utf-8")
    for p in [target,out]:p.chmod(0o444)
    summary.update({"status":"passed","completed_at_utc":now(),"wall_seconds":round(time.perf_counter()-start,6),"originals":files,"zip_crc_passed":True,"zip_members":zip_members,"license_verified_from_official_page":True,"license_id":C["license_id"],"publisher_checksum_supplied":False,"metadata_claimed_instances":metadata["data"].get("num_instances"),"metadata_missing_flag":metadata["data"].get("has_missing_values"),"file_content_modified":False,"data_quality_accepted":False,"acquisition_script_sha256":sha(Path(__file__)),"source_config_sha256":sha(ROOT/"configs/action3_data_source.json")})
    write_json(REPORT/"acquisition_result.json",summary)
    emit("acquisition_finished",status="passed",result=summary)
except Exception as e:
    summary.update({"status":"failed","failed_at_utc":now(),"error":type(e).__name__+": "+str(e),"wall_seconds":time.perf_counter()-start})
    write_json(REPORT/"acquisition_result.json",summary);(REPORT/"acquisition_failure.log").write_text(traceback.format_exc(),encoding="utf-8");emit("acquisition_finished",status="failed",error=summary["error"]);raise
